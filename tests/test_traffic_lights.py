from __future__ import annotations

import math

import numpy as np

from CarlaBEV.config import (
    EnvConfig,
    RandomNavigationReset,
    build_random_navigation_options,
)
from CarlaBEV.envs import CarlaBEV
from CarlaBEV.policies import Autopilot, AutopilotConfig
from CarlaBEV.semantics import SemanticClass, ids_to_rgb
from CarlaBEV.src.actors.traffic_light import (
    TrafficLight,
    TrafficLightState,
)
from CarlaBEV.src.deeprl.carl_reward_fn import CaRLRewardFn
from CarlaBEV.src.deeprl.reward import RewardFn
from CarlaBEV.src.planning.town01_canonical_graph import load_canonical_vehicle_graph
from CarlaBEV.src.scenes.scenarios.red_light_running import RedLightRunningScenario
from CarlaBEV.src.scenes.scene import Scene
from CarlaBEV.src.scenes.signals import (
    build_map_traffic_lights,
    load_map_signals,
)
from CarlaBEV.src.units import UnitContract
from CarlaBEV.wrappers.rgb_to_semantic import (
    ids_to_semantic_mask,
    rgb_to_semantic_mask,
)


def test_town01_signals_match_canonical_graph_and_have_conflict_free_cycles():
    graph = load_canonical_vehicle_graph("Town01")
    data = load_map_signals("Town01")
    assert len(data.groups) == 12
    assert len(data.stops) == 36

    entry_lanes = {
        f"{d['canonical_road_id']}:{d['canonical_lane_id']}"
        for _, d in graph.nodes(data=True)
        if d.get("node_kind") == "junction_entry"
    }
    assert not (set(data.by_lane) - entry_lanes)

    # Phase order p0 -> p1 -> p2 with 2 s all-red clearance when group phase = 0
    zero_lights = build_map_traffic_lights("Town01")
    g0 = [light for light in zero_lights if light.group_id == "group_00"]
    assert len(g0) == 3
    p0, p1, p2 = g0
    assert p0.cycle.state_at(0.0) == TrafficLightState.GREEN
    assert p0.cycle.state_at(10.0) == TrafficLightState.YELLOW
    assert all(light.cycle.state_at(13.5) == TrafficLightState.RED for light in g0)
    assert p1.cycle.state_at(15.0) == TrafficLightState.GREEN
    assert p2.cycle.state_at(30.0) == TrafficLightState.GREEN

    # Seeded phases remain strictly mutually exclusive across all 12 groups
    seeded = build_map_traffic_lights("Town01", np_rng=np.random.default_rng(7))
    by_group: dict[str, list[TrafficLight]] = {}
    for light in seeded:
        by_group.setdefault(light.group_id, []).append(light)
        _, _, half_span_m = light.stop_line_m()
        assert math.isclose(half_span_m, 2.0, abs_tol=1e-6)
        restored = TrafficLight.from_spec(light.to_spec())
        assert restored.light_id == light.light_id
        assert restored.group_id == light.group_id
        assert restored.junction_id == light.junction_id
        assert restored.lane == light.lane
        assert restored.cycle == light.cycle

    for group_lights in by_group.values():
        for step in range(90):
            t = step * 0.5
            non_red = [
                light
                for light in group_lights
                if light.cycle.state_at(t) != TrafficLightState.RED
            ]
            assert len(non_red) <= 1


def test_procedural_signals_off_by_default_and_preserve_scene_when_toggled():
    env_off = CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            obs_mode="bev_rgb",
            scene_library_enabled=False,
        )
    )
    env_on = CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            obs_mode="bev_rgb",
            signals_enabled=True,
            scene_library_enabled=False,
        )
    )
    try:
        opts_off = build_random_navigation_options(
            RandomNavigationReset(difficulty_preset_id="easy")
        )
        opts_on = build_random_navigation_options(
            RandomNavigationReset(difficulty_preset_id="easy", signals_enabled=True)
        )
        env_off.reset(seed=11, options=opts_off)
        env_on.reset(seed=11, options=opts_on)

        assert env_off.map.actor_manager.actors["traffic_light"] == []
        lights_a = env_on.map.actor_manager.actors["traffic_light"]
        assert len(lights_a) == 36

        # Same ego route and physical NPCs regardless of signals_enabled
        # (npc_uid intentionally hashes scene_key, which includes signals_enabled).
        assert env_off.scene_spec.agent.to_dict() == env_on.scene_spec.agent.to_dict()

        def strip_uid(d):
            return {k: v for k, v in d.items() if k != "npc_uid"}

        assert [strip_uid(n.to_dict()) for n in env_off.scene_spec.npcs] == [
            strip_uid(n.to_dict()) for n in env_on.scene_spec.npcs
        ]

        # Generation identity distinguishes signals off vs on
        id_off = env_off._scene_generation_identity(opts_off).key()
        id_on = env_on._scene_generation_identity(opts_on).key()
        assert id_off != id_on

        # Same seed -> identical phases; different seed -> different phases
        offsets_a = [light.cycle.offset_s for light in lights_a]
        env_on.reset(seed=11, options=opts_on)
        offsets_a2 = [
            light.cycle.offset_s
            for light in env_on.map.actor_manager.actors["traffic_light"]
        ]
        assert offsets_a == offsets_a2

        env_on.reset(seed=12, options=opts_on)
        offsets_b = [
            light.cycle.offset_s
            for light in env_on.map.actor_manager.actors["traffic_light"]
        ]
        assert offsets_b != offsets_a
    finally:
        env_off.close()
        env_on.close()


def test_seven_class_mask_keeps_drivable_and_maps_red_and_yellow_to_signal_channel():
    ids = np.array(
        [
            [
                int(SemanticClass.NON_DRIVABLE),
                int(SemanticClass.DRIVABLE),
                int(SemanticClass.SIDEWALK),
            ],
            [
                int(SemanticClass.TRAFFIC_LIGHT_RED),
                int(SemanticClass.TRAFFIC_LIGHT_YELLOW),
                int(SemanticClass.TRAFFIC_LIGHT_GREEN),
            ],
        ],
        dtype=np.uint8,
    )
    mask_ids = ids_to_semantic_mask(ids, mode="7-class")
    mask_rgb = rgb_to_semantic_mask(ids_to_rgb(ids), mode="7-class")
    assert np.array_equal(mask_ids, mask_rgb)

    # Channel 1 = drivable: active under DRIVABLE and all 3 traffic light states
    assert mask_ids[1, 0, 1] == 1.0
    assert mask_ids[1, 1, 0] == 1.0  # RED
    assert mask_ids[1, 1, 1] == 1.0  # YELLOW
    assert mask_ids[1, 1, 2] == 1.0  # GREEN

    # Channel 6 = traffic_light_red: active on RED and YELLOW, off on GREEN
    assert mask_ids[6, 1, 0] == 1.0  # RED
    assert mask_ids[6, 1, 1] == 1.0  # YELLOW
    assert mask_ids[6, 1, 2] == 0.0  # GREEN


def test_signal_compliance_tracker_ignores_light_switches():
    units = UnitContract.from_env_config({"size": 128})
    scene = Scene(size=128, action_space="continuous", units=units)

    # Two separate northbound lights placed along the same lane; switching from
    # one to another must not register a crossing unless the same light's gap
    # transitions from >= 0 to < 0 while red.
    rx = [20.0, 20.0, 20.0]
    ry = [100.0, 60.0, 20.0]
    light_a = TrafficLight(
        pos_x=20.0,
        pos_y=90.0,
        orientation="horizontal",
        signal_state=TrafficLightState.GREEN,
        units=units,
        controls_heading="north",
        light_id="light_a",
    )
    light_b = TrafficLight(
        pos_x=20.0,
        pos_y=50.0,
        orientation="horizontal",
        signal_state=TrafficLightState.RED,
        units=units,
        controls_heading="north",
        light_id="light_b",
    )
    scene.reset_scene(
        {
            "agent": (rx, ry, 0.0, 10.0),
            "vehicle": [],
            "pedestrian": [],
            "target": [],
            "traffic_light": [light_a, light_b],
        }
    )
    # Simulate an artificial jump directly past light_b while previously tracking light_a
    scene._signal_prev_light_key = "light_a"
    scene._signal_prev_gap_m = 2.0
    # Place ego just past light_b (front past stop line, rear still before it)
    bx_m, by_m, _ = light_b.stop_line_m()
    scene.hero.x_m = bx_m
    scene.hero.y_m = by_m + 1.0  # heading north (-pi/2): front is at by_m - ~2.5
    scene.hero.yaw = -math.pi / 2
    scene._track_ego_signal_compliance()
    assert scene.red_light_violations == 0


def test_reward_functions_apply_non_terminal_red_light_penalty():
    base_info = {
        "hero": {
            "state_m": (10.0, 10.0, 0.0, 5.0),
            "last_state_m": (9.5, 10.0, 0.0, 5.0),
            "dist2wp_m": 0.1,
            "set_point_m": (12.0, 10.0, 0.0),
            "next_wps_m": ([10.0, 20.0], [10.0, 10.0], [0.0, 0.0]),
            "accel_long": 0.0,
            "accel_lat": 0.0,
            "jerk_long": 0.0,
            "jerk_mag": 0.0,
            "yaw_rate": 0.0,
            "yaw_accel": 0.0,
        },
        "scene": {
            "dist2goal_m": 40.0,
            "dist2goal_t_1_m": 40.5,
            "speed_limit_mps": 10.0,
        },
        "collision": {
            "collided": None,
            "actor_id": None,
            "tile_class": int(SemanticClass.DRIVABLE),
            "map_blocking": False,
            "map_offroad": False,
            "actors_state": [],
        },
        "signals": {"state": "red", "gap_m": -0.5, "red_light_violations": 0},
    }

    # Shaping RewardFn
    r_clean = RewardFn(red_light_penalty=-1.0)
    r_viol = RewardFn(red_light_penalty=-1.0)
    rew0, term0, cause0, _ = r_clean.step(
        {**base_info, "signals": {"red_light_violations": 0}}
    )
    rew1, term1, cause1, info1 = r_viol.step(
        {**base_info, "signals": {"red_light_violations": 1}}
    )
    assert not term0 and not term1 and cause1 is None
    assert math.isclose(rew1 - rew0, -1.0, abs_tol=1e-6)
    assert info1["reward"]["red_light_penalty"] == -1.0
    # Second step with same cumulative count incurs no additional penalty
    rew2, term2, _, info2 = r_viol.step(
        {**base_info, "signals": {"red_light_violations": 1}}
    )
    assert not term2 and info2["reward"]["red_light_penalty"] == 0.0
    assert rew2 > rew1

    # CaRLRewardFn
    c_clean = CaRLRewardFn(red_light_penalty=-5.0)
    c_viol = CaRLRewardFn(red_light_penalty=-5.0)
    c_clean.reset([0.0, 100.0], [20.0, 20.0])
    c_viol.reset([0.0, 100.0], [20.0, 20.0])
    crew0, cterm0, _, _ = c_clean.step(
        {**base_info, "signals": {"red_light_violations": 0}}
    )
    crew1, cterm1, ccause1, cinfo1 = c_viol.step(
        {**base_info, "signals": {"red_light_violations": 1}}
    )
    assert not cterm0 and not cterm1 and ccause1 is None
    assert math.isclose(crew1 - crew0, -5.0, abs_tol=1e-6)
    assert cinfo1["reward"]["red_light_penalty"] == -5.0


def test_red_light_runner_uses_canonical_graph_across_all_12_town01_junctions():
    units = UnitContract.from_env_config({"size": 128})
    scenario = RedLightRunningScenario(map_size=128, map_name="Town01", units=units)
    templates = scenario._junction_templates()
    assert len(templates) == 12
    assert len({t.junction_id for t in templates}) == 12


def test_autopilot_obeys_procedural_town01_signals():
    env = CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            obs_mode="bev_rgb",
            action_mode="discrete",
            action_profile_id="discrete30_v1",
            max_episode_duration_s=120.0,
            signals_enabled=True,
            scene_library_enabled=False,
        )
    )
    policy = Autopilot(AutopilotConfig(use_signals=True))
    opts = build_random_navigation_options(
        RandomNavigationReset(
            difficulty_preset_id="easy",
            route_dist_range=(80, 150),
            signals_enabled=True,
        )
    )
    try:
        violations = 0
        successes = 0
        for seed in range(5):
            env.reset(seed=seed, options=opts)
            policy.reset(env)
            done = False
            while not done:
                _, _, terminated, truncated, info = env.step(policy.act(env))
                done = terminated or truncated
            ep = info["episode_info"]
            violations += int(ep["red_light_violations"])
            if ep["termination"] == "success":
                successes += 1
        assert violations == 0
        assert successes >= 4
    finally:
        env.close()
