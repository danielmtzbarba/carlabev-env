"""Tests for ego-triggered scenario behaviours (trigger_mode), line/point/headway triggers,
seeded red-light-runner parameters, and HazardInfo contracts (ENV-02).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from CarlaBEV.config import (
    AuthoredSceneReset,
    EnvConfig,
    ScenarioConfigReset,
    build_reset_options,
)
from CarlaBEV.contracts import HazardInfo, public_info
from CarlaBEV.envs import CarlaBEV
from CarlaBEV.src.actors.behavior.framework import (
    AnyOf,
    BehaviorContext,
    EgoNearLineM,
    EgoNearPointM,
    EgoTimeHeadwayBelowS,
    EgoTimeToLineBelowS,
    EgoTimeToPointBelowS,
    trigger_from_spec,
)
from CarlaBEV.src.actors.behavior.jaywalk import (
    CrossBehavior,
    StopMidBehavior,
    StopReturnBehavior,
)
from CarlaBEV.src.actors.behavior.lead_brake import LeadBrakeBehavior
from CarlaBEV.src.actors.behavior.red_light_runner import RedLightRunnerBehavior
from CarlaBEV.src.actors.behavior.registry import behavior_from_spec, behavior_to_spec
from CarlaBEV.src.scenes.scene_spec import VariationRequest, apply_variation


def _env_cfg(**overrides) -> EnvConfig:
    defaults = dict(
        render_mode="rgb_array",
        scene_library_enabled=False,
        max_episode_duration_s=10.0,
    )
    defaults.update(overrides)
    return EnvConfig(**defaults)


def _ctx(
    *,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    ego_v: float,
    actor_x: float = 0.0,
    actor_y: float = 0.0,
    t: float = 0.1,
    dt: float = 0.1,
) -> BehaviorContext:
    ego = SimpleNamespace(x_m=ego_x, y_m=ego_y, yaw=ego_yaw, v_mps=ego_v)
    actor = SimpleNamespace(_controller=SimpleNamespace(x_m=actor_x, y_m=actor_y))
    return BehaviorContext(actor=actor, t=t, dt=dt, ego=ego)


# ---------------------------------------------------------------------------
# 1. Analytic unit tests for all 5 triggers & spec round-trips
# ---------------------------------------------------------------------------


def test_ego_time_headway_below_s_analytic():
    trig = EgoTimeHeadwayBelowS(seconds=1.5, lateral_margin_m=3.0, max_distance_m=25.0)
    # Ego moving east (+x) at 10 m/s, actor at x=20 m -> headway = 2.0 s (no)
    assert not trig.fires(
        _ctx(ego_x=0.0, ego_y=0.0, ego_yaw=0.0, ego_v=10.0, actor_x=20.0, actor_y=0.0),
        0.0,
    )
    # At x=5 m -> forward=15 m, headway=1.5 s (yes)
    assert trig.fires(
        _ctx(ego_x=5.0, ego_y=0.0, ego_yaw=0.0, ego_v=10.0, actor_x=20.0, actor_y=0.0),
        0.0,
    )
    # Ego stopped -> does not fire
    assert not trig.fires(
        _ctx(ego_x=15.0, ego_y=0.0, ego_yaw=0.0, ego_v=0.0, actor_x=20.0, actor_y=0.0),
        0.0,
    )
    # Actor laterally outside margin -> does not fire
    assert not trig.fires(
        _ctx(ego_x=10.0, ego_y=0.0, ego_yaw=0.0, ego_v=10.0, actor_x=20.0, actor_y=4.0),
        0.0,
    )
    # Actor behind ego -> does not fire
    assert not trig.fires(
        _ctx(ego_x=25.0, ego_y=0.0, ego_yaw=0.0, ego_v=10.0, actor_x=20.0, actor_y=0.0),
        0.0,
    )
    assert trigger_from_spec(trig.to_spec()) == trig


def test_ego_near_point_and_time_to_point_analytic():
    near = EgoNearPointM(point_m=(10.0, 20.0), meters=5.0)
    assert not near.fires(
        _ctx(ego_x=10.0, ego_y=26.0, ego_yaw=-math.pi / 2, ego_v=10.0), 0.0
    )
    assert near.fires(
        _ctx(ego_x=10.0, ego_y=25.0, ego_yaw=-math.pi / 2, ego_v=0.0), 0.0
    )
    assert trigger_from_spec(near.to_spec()) == near

    ttp = EgoTimeToPointBelowS(point_m=(10.0, 20.0), seconds=2.0, lateral_margin_m=4.0)
    # Moving north (-y, yaw=-pi/2) at 10 m/s: at y=45 -> 2.5 s (no); at y=40 -> 2.0 s (yes)
    assert not ttp.fires(
        _ctx(ego_x=10.0, ego_y=45.0, ego_yaw=-math.pi / 2, ego_v=10.0), 0.0
    )
    assert ttp.fires(
        _ctx(ego_x=10.0, ego_y=40.0, ego_yaw=-math.pi / 2, ego_v=10.0), 0.0
    )
    # Moving away (+y, yaw=+pi/2) -> no
    assert not ttp.fires(
        _ctx(ego_x=10.0, ego_y=30.0, ego_yaw=math.pi / 2, ego_v=10.0), 0.0
    )
    assert trigger_from_spec(ttp.to_spec()) == ttp


def test_ego_near_line_and_time_to_line_lane_invariance():
    # World-fixed horizontal crosswalk across an 8 m road: x in [6, 14], y = 20
    near_line = EgoNearLineM(p0_m=(6.0, 20.0), p1_m=(14.0, 20.0), meters=5.0)
    # Right lane (x=12) and left lane (x=8) both 5 m south of line -> fire identically
    assert near_line.fires(
        _ctx(ego_x=12.0, ego_y=25.0, ego_yaw=-math.pi / 2, ego_v=0.0), 0.0
    )
    assert near_line.fires(
        _ctx(ego_x=8.0, ego_y=25.0, ego_yaw=-math.pi / 2, ego_v=0.0), 0.0
    )
    # Parallel street (x=30) -> does NOT fire
    assert not near_line.fires(
        _ctx(ego_x=30.0, ego_y=20.0, ego_yaw=-math.pi / 2, ego_v=10.0), 0.0
    )
    assert trigger_from_spec(near_line.to_spec()) == near_line

    ttl = EgoTimeToLineBelowS(
        p0_m=(6.0, 20.0), p1_m=(14.0, 20.0), seconds=2.0, max_distance_m=32.0
    )
    # Moving north (-y) at 10 m/s from either right lane (x=12) or left lane (x=8)
    for lane_x in (8.0, 10.0, 12.0):
        assert not ttl.fires(
            _ctx(ego_x=lane_x, ego_y=41.0, ego_yaw=-math.pi / 2, ego_v=10.0), 0.0
        )
        assert ttl.fires(
            _ctx(ego_x=lane_x, ego_y=40.0, ego_yaw=-math.pi / 2, ego_v=10.0), 0.0
        )
    # Parallel to line (heading east, yaw=0) -> does NOT fire
    assert not ttl.fires(_ctx(ego_x=10.0, ego_y=25.0, ego_yaw=0.0, ego_v=10.0), 0.0)
    # Driving away (heading south, yaw=+pi/2) -> does NOT fire
    assert not ttl.fires(
        _ctx(ego_x=10.0, ego_y=25.0, ego_yaw=math.pi / 2, ego_v=10.0), 0.0
    )
    # Past the line (y=15 heading north) -> does NOT fire
    assert not ttl.fires(
        _ctx(ego_x=10.0, ego_y=15.0, ego_yaw=-math.pi / 2, ego_v=10.0), 0.0
    )
    # Exceeds max_distance_m -> does NOT fire
    assert not ttl.fires(
        _ctx(ego_x=10.0, ego_y=55.0, ego_yaw=-math.pi / 2, ego_v=20.0), 0.0
    )
    assert trigger_from_spec(ttl.to_spec()) == ttl


def test_behavior_registry_round_trip_for_all_reactive_and_runner_behaviors():
    line_trigger = AnyOf(
        (
            EgoTimeToLineBelowS(p0_m=(6.0, 20.0), p1_m=(14.0, 20.0), seconds=2.0),
            EgoNearLineM(p0_m=(6.0, 20.0), p1_m=(14.0, 20.0), meters=6.0),
        )
    )
    cases = [
        ("vehicle", RedLightRunnerBehavior(start_delay=0.0)),
        ("vehicle", RedLightRunnerBehavior(start_delay=1.5)),
        ("vehicle", RedLightRunnerBehavior(launch_trigger=line_trigger)),
        (
            "vehicle",
            LeadBrakeBehavior(
                start_brake_t=2.5,
                dec_rate=4.0,
                brake_trigger=EgoTimeHeadwayBelowS(seconds=1.2),
            ),
        ),
        ("pedestrian", CrossBehavior(start_trigger=line_trigger)),
        ("pedestrian", StopMidBehavior(start_trigger=line_trigger)),
        (
            "pedestrian",
            StopReturnBehavior(yield_duration=1.1, start_trigger=line_trigger),
        ),
    ]
    for kind, beh in cases:
        spec = behavior_to_spec(beh)
        rebuilt = behavior_from_spec(kind, spec)
        assert rebuilt is not None
        assert rebuilt.to_spec() == beh.to_spec()


# ---------------------------------------------------------------------------
# 2. Control property (non_reactive) vs Reactivity (reactive) integration
# ---------------------------------------------------------------------------


def _rollout_npc_trajectories(env: CarlaBEV, seed: int, options: dict, action: int):
    env.reset(seed=seed, options=dict(options))
    trajs: dict[str, list[tuple[float, float]]] = {}
    ep_info = None
    for _ in range(90):
        _, _, term, trunc, info = env.step(action)
        for kind in ("pedestrian", "vehicle"):
            for actor in env.map.actor_manager.actors.get(kind, []):
                trajs.setdefault(actor.npc_id, []).append(
                    (round(actor._controller.x_m, 6), round(actor._controller.y_m, 6))
                )
        if term or trunc:
            ep_info = info["episode_info"]
            break
    return trajs, ep_info


@pytest.mark.parametrize(
    ("scene", "level"),
    [
        ("jaywalk", 1),
        ("jaywalk", 3),
        ("jaywalk", 4),
        ("lead_brake", 1),
        ("lead_brake", 3),
        ("red_light_runner", 1),
    ],
)
def test_non_reactive_control_is_ego_independent_and_reactive_diverges(
    scene: str, level: int
):
    env = CarlaBEV(_env_cfg(max_episode_duration_s=9.0))
    try:
        reactive_diverged = 0
        for seed in range(5):
            # 1. non_reactive: EVERY NPC trajectory must be identical across coast/brake/gas
            opts_nr = {"scene": scene, "level": level, "trigger_mode": "non_reactive"}
            t_coast, e_coast = _rollout_npc_trajectories(env, seed, opts_nr, 0)
            t_brake, _ = _rollout_npc_trajectories(env, seed, opts_nr, 2)
            t_gas, _ = _rollout_npc_trajectories(env, seed, opts_nr, 1)
            for npc_id, pts in t_coast.items():
                for other in (t_brake, t_gas):
                    n = min(len(pts), len(other[npc_id]))
                    assert pts[:n] == other[npc_id][:n], (
                        f"non_reactive diverged for {scene} L{level} seed={seed} npc={npc_id}"
                    )
            assert e_coast is not None
            hz_nr = HazardInfo.model_validate(e_coast["hazard"])
            assert hz_nr.trigger_mode == "non_reactive"

            # 2. reactive: key hazard actor trajectory must depend on ego action
            opts_r = {"scene": scene, "level": level, "trigger_mode": "reactive"}
            tr_coast, er_coast = _rollout_npc_trajectories(env, seed, opts_r, 0)
            tr_brake, er_brake = _rollout_npc_trajectories(env, seed, opts_r, 2)
            assert er_coast is not None and er_brake is not None
            hz_r = HazardInfo.model_validate(er_coast["hazard"])
            assert hz_r.trigger_mode == "reactive"
            hz_id = hz_r.npc_id
            n = min(len(tr_coast[hz_id]), len(tr_brake[hz_id]))
            if tr_coast[hz_id][:n] != tr_brake[hz_id][:n]:
                reactive_diverged += 1
        assert reactive_diverged == 5
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 3. Red-light runner diversity, variation protection, authored JSON & telemetry
# ---------------------------------------------------------------------------


def test_red_light_runner_seeded_diversity_and_variation_scripted_protection():
    env = CarlaBEV(_env_cfg())
    try:
        intersections = set()
        speeds = set()
        for seed in range(25):
            _, info = env.reset(
                seed=seed,
                options={
                    "scene": "red_light_runner",
                    "level": 1,
                    "trigger_mode": "reactive",
                },
            )
            assert info["scenario"]["trigger_mode"] == "reactive"
            intersections.add(info["scenario"]["intersection_index"])
            speeds.add(round(float(env.map.hero.target_speed_mps), 2))
        assert len(intersections) >= 6
        assert len(speeds) >= 15

        # Variation layer must treat the runner as scripted (zero route-phase trimming).
        spec = env.scene_spec
        assert spec is not None
        assert spec.npcs[0].behavior is not None
        _, report = apply_variation(
            spec,
            VariationRequest(seed=42, profile="spawn_phase_v1"),
            metric=env.units.metric,
            drivable_mask=env.map._drivable_mask,
        )
        npc_rep = report["npcs"][spec.npcs[0].npc_id]
        assert npc_rep["trimmed_waypoints"] == 0
        assert npc_rep["phase_m"] == 0.0
    finally:
        env.close()


def test_reset_builders_authored_fsm_and_vector_hazard_collation(tmp_path: Path):
    # Reset builders accept trigger_mode cleanly
    sc_opts = build_reset_options(
        ScenarioConfigReset(scenario_id="jaywalk", level=2, trigger_mode="reactive")
    )
    assert sc_opts["trigger_mode"] == "reactive"
    auth_opts = build_reset_options(
        AuthoredSceneReset(config_file="dummy.json", trigger_mode="reactive")
    )
    assert auth_opts["trigger_mode"] == "reactive"

    # Authored JSON using inline ego_time_to_line_below_s FSM loads and fires
    base_path = (
        Path(__file__).resolve().parents[1]
        / "CarlaBEV"
        / "assets"
        / "scenes"
        / "jaywalk-01.01.json"
    )
    authored = json.loads(base_path.read_text(encoding="utf-8"))
    authored["trigger_mode"] = "reactive"
    for actor in authored["actors"]:
        if actor["type"] == "pedestrian":
            p0_m = [float(actor["rx"][0]) * 0.5, float(actor["ry"][0]) * 0.5]
            p1_m = [float(actor["rx"][-1]) * 0.5, float(actor["ry"][-1]) * 0.5]
            actor["role"] = "hazard"
            actor["behavior"] = {
                "type": "fsm",
                "name": "reactive_cross",
                "initial": "waiting",
                "states": {
                    "waiting": {
                        "speed_mps": 0.0,
                        "on_enter": [{"type": "set_initial_speed", "speed_mps": 0.0}],
                        "transitions": [
                            {
                                "trigger": {
                                    "type": "ego_time_to_line_below_s",
                                    "p0_m": p0_m,
                                    "p1_m": p1_m,
                                    "seconds": 3.0,
                                },
                                "to": "crossing",
                            }
                        ],
                    },
                    "crossing": {"speed_mps": None, "transitions": []},
                },
            }
    custom_file = tmp_path / "jaywalk_reactive.json"
    custom_file.write_text(json.dumps(authored), encoding="utf-8")

    env = CarlaBEV(_env_cfg(max_episode_duration_s=5.0))
    try:
        _, rinfo = env.reset(
            seed=0,
            options=build_reset_options(
                AuthoredSceneReset(
                    config_file=str(custom_file), trigger_mode="reactive"
                )
            ),
        )
        assert rinfo["scenario"]["trigger_mode"] == "reactive"
        ep_info = None
        for _ in range(60):
            _, _, term, trunc, info = env.step(1)
            if term or trunc:
                ep_info = info["episode_info"]
                break
        assert ep_info is not None
        hz = HazardInfo.model_validate(ep_info["hazard"])
        assert hz.trigger_mode == "reactive"
        assert hz.fired is True
        assert hz.trigger_t_s is not None
    finally:
        env.close()

    # Vector collation when one slot has fired=True (trigger_t_s present) and
    # the other has fired=False (trigger_t_s absent).
    env = CarlaBEV(_env_cfg(max_episode_duration_s=4.0))
    try:
        _, _ = env.reset(
            seed=1, options={"scene": "jaywalk", "level": 1, "trigger_mode": "reactive"}
        )
        info_fired = None
        for _ in range(50):
            _, _, term, trunc, info = env.step(1)
            if term or trunc:
                info_fired = info
                break
        _, _ = env.reset(
            seed=1, options={"scene": "jaywalk", "level": 1, "trigger_mode": "reactive"}
        )
        info_unfired = None
        for _ in range(50):
            _, _, term, trunc, info = env.step(2)  # full brake -> never triggers
            if term or trunc:
                info_unfired = info
                break
    finally:
        env.close()

    assert info_fired is not None and info_unfired is not None
    assert info_fired["episode_info"]["hazard"]["fired"] is True
    assert "trigger_t_s" in info_fired["episode_info"]["hazard"]
    assert info_unfired["episode_info"]["hazard"]["fired"] is False
    assert "trigger_t_s" not in info_unfired["episode_info"]["hazard"]

    class _Replay(gym.Env):
        observation_space = gym.spaces.Box(0, 1, (1,))
        action_space = gym.spaces.Discrete(2)

        def __init__(self, payload):
            self._payload = payload

        def reset(self, *, seed=None, options=None):
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(1, dtype=np.float32), 0.0, True, False, self._payload

    for order in ((info_fired, info_unfired), (info_unfired, info_fired)):
        envs = gym.vector.SyncVectorEnv([lambda p=p: _Replay(p) for p in order])
        try:
            envs.reset()
            _, _, _, _, merged = envs.step(np.zeros(2, dtype=int))
            first_fired = order[0] is info_fired
            assert merged["episode_info"]["hazard"]["_trigger_t_s"].tolist() == [
                first_fired,
                not first_fired,
            ]
        finally:
            envs.close()

    # Validate invalid trigger_mode fails loudly
    env = CarlaBEV(_env_cfg())
    try:
        with pytest.raises(ValueError, match="trigger_mode"):
            env.reset(seed=0, options={"scene": "jaywalk", "trigger_mode": "invalid"})
    finally:
        env.close()

    # public_info rejects invalid HazardInfo extra fields
    with pytest.raises(Exception):
        public_info(
            {
                "episode_info": {
                    "hazard": {
                        "npc_id": "pedestrian:000",
                        "trigger_mode": "reactive",
                        "fired": True,
                        "extra_key": 1,
                    }
                }
            }
        )
