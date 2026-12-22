import json
import math
import subprocess
import sys
from types import SimpleNamespace

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from CarlaBEV.cli import run_sim
from CarlaBEV.config import (
    EnvConfig,
    RandomNavigationReset,
    ScenarioConfigReset,
    build_random_navigation_options,
    build_scenario_config_options,
    get_action_profile_spec,
)
from CarlaBEV.envs import CarlaBEV
from CarlaBEV.policies import Autopilot, AutopilotConfig
from CarlaBEV.src.actors.hero import ContinuousAgent
from CarlaBEV.src.control.autopilot import visibility_speed_cap
from CarlaBEV.src.geometry.body import Body, Footprint
from CarlaBEV.src.units import UnitContract

CAR = Footprint.car(4.5, 1.8, 2.9)
PEDESTRIAN = Footprint.circle(0.3)


class KinematicActor:
    """Exposes kinematics only, so reading behaviour internals raises."""

    def __init__(self, x, y, yaw=0.0, v=0.0, footprint=CAR, npc_id="vehicle:000"):
        self.x_m, self.y_m, self.yaw, self.v_mps = x, y, yaw, v
        self.footprint, self.npc_id = footprint, npc_id
        self.length_m = footprint.length_m

    def body(self):
        return Body(self.footprint, self.x_m, self.y_m, self.yaw, self.v_mps)


def straight_env(*actors, lights=(), speed=9.0, pedestrians=()):
    xs = np.linspace(0.0, 800.0, 200)
    hero = ContinuousAgent(
        (xs, np.full_like(xs, 100.0)), 128, spawn_jitter_m=(0.0, 0.0)
    )
    hero.v_mps = speed
    groups = {
        "vehicle": list(actors),
        "pedestrian": list(pedestrians),
        "traffic_light": list(lights),
    }
    manager = SimpleNamespace(actors=groups, _has_valid_route=lambda actor: True)
    scene = SimpleNamespace(hero=hero, actor_manager=manager, junctions=None)
    return SimpleNamespace(
        map=scene,
        units=UnitContract(),
        cfg=EnvConfig(action_mode="continuous", action_profile_id="continuous_gsb_v1"),
        control_dt_s=0.1,
    )


def decide(env, **config):
    policy = Autopilot(AutopilotConfig(**config))
    policy.reset(env)
    return policy.act(env), policy.last_debug


def ahead(env, forward, lateral=0.0, **kwargs):
    hero = env.map.hero
    return KinematicActor(hero.x_m + forward, hero.y_m + lateral, **kwargs)


def test_free_road_accelerates_straight():
    action, debug = decide(straight_env(speed=3.0))
    assert debug["constraint"] == "free"
    assert action[0] > 0.0 and action[2] == 0.0
    assert abs(action[1]) < 1e-6


@pytest.mark.parametrize("speed", [0.2, 3.0, 9.0, 15.0])
def test_steering_inverse_round_trips(speed):
    hero = straight_env(speed=speed).map.hero
    for delta in (-0.5, -0.5, 0.5, 1.0):
        target = delta * hero.steering(1.0)
        _, steer, _ = Autopilot._to_gas_steer_brake(hero, 0.0, target)
        assert hero.steering(steer) == pytest.approx(target, abs=1e-6)


def test_visibility_cap_stops_within_range():
    cap = visibility_speed_cap(32.0, 6.0, 0.3)
    assert cap * 0.3 + cap**2 / 12.0 == pytest.approx(32.0)


def test_stopped_lead_brakes():
    env = straight_env()
    env.map.actor_manager.actors["vehicle"] = [ahead(env, 14.0)]
    action, debug = decide(env)
    assert debug["constraint"] in {"lead", "conflict", "emergency"}
    assert action[2] > 0.0


def test_pedestrian_stepping_in_from_the_side_brakes():
    env = straight_env()
    walker = ahead(
        env, 12.0, -4.0, yaw=math.pi / 2, v=2.5, footprint=PEDESTRIAN, npc_id="p"
    )
    env.map.actor_manager.actors["pedestrian"] = [walker]
    action, debug = decide(env)
    assert debug["constraint"] in {"pedestrian", "emergency"}
    assert debug["conflict_npc_id"] == "p"
    assert action[2] > 0.0


def test_oncoming_traffic_in_the_next_lane_is_ignored():
    env = straight_env()
    env.map.actor_manager.actors["vehicle"] = [ahead(env, 10.0, -2.2, yaw=math.pi)]
    _, debug = decide(env)
    assert debug["constraint"] == "free"


@pytest.mark.parametrize("use_signals, expected", [(True, "signal"), (False, "free")])
def test_red_light(use_signals, expected):
    env = straight_env()
    hero = env.map.hero
    line = (hero.x_m + 20.0, hero.y_m, 4.0)
    env.map.actor_manager.actors["traffic_light"] = [
        SimpleNamespace(controlled_yaw=0.0, state_name="red", stop_line_m=lambda: line)
    ]
    _, debug = decide(env, use_signals=use_signals)
    assert debug["constraint"] == expected


@pytest.mark.parametrize("profile", ["discrete9_v1", "discrete30_v1"])
def test_discrete_mapping(profile):
    actions = get_action_profile_spec(profile).discrete_actions
    hero = straight_env(speed=5.0).map.hero
    policy = Autopilot()
    assert actions[policy._nearest_discrete(actions, [0.0, 0.0, 1.0], hero)][2] == 1.0
    cruise = actions[policy._nearest_discrete(actions, [0.7, 0.0, 0.0], hero)]
    assert cruise[0] > 0.0 and cruise[1] == 0.0 and cruise[2] == 0.0


def test_stalled_ego_keeps_throttle_at_full_steering_demand():
    actions = get_action_profile_spec("discrete30_v1").discrete_actions
    hero = straight_env(speed=0.2).map.hero
    chosen = actions[Autopilot()._nearest_discrete(actions, [0.4, 1.0, 0.0], hero)]
    assert chosen[0] > 0.0


def test_emergency_brake_for_a_close_obstacle():
    env = straight_env()
    env.map.actor_manager.actors["vehicle"] = [ahead(env, 9.0, v=0.0)]
    action, debug = decide(env)
    assert debug["constraint"] == "emergency"
    assert action[2] == pytest.approx(1.0)


def test_curve_cap_slows_before_a_corner():
    env = straight_env(speed=9.0)
    hero = env.map.hero
    x0, y0 = hero.x_m, hero.y_m
    straight = np.arange(0.0, 12.0, 1.0)
    angle = np.linspace(0.0, math.pi / 2, 12)
    hero.cx_m = np.concatenate((x0 + straight, x0 + 12.0 + 6.0 * np.sin(angle)))
    hero.cy_m = np.concatenate(
        (np.full_like(straight, y0), y0 + 6.0 * (1 - np.cos(angle)))
    )
    action, debug = decide(env)
    assert debug["constraint"] == "curve"
    assert action[0] == 0.0 and action[2] > 0.0


def test_yields_to_traffic_inside_a_junction(monkeypatch):
    env = straight_env(speed=5.0)
    env.map.actor_manager.actors["vehicle"] = []
    zone = SimpleNamespace(junction_id="j")
    monkeypatch.setattr(
        "CarlaBEV.src.actors.traffic_policy.yield_point_ahead",
        lambda *args: (zone, 6.0, "inside:vehicle"),
    )
    action, debug = decide(env)
    assert debug["constraint"] == "yield"
    assert action[2] > 0.0


def _options():
    return build_random_navigation_options(
        RandomNavigationReset(difficulty_preset_id="easy")
    )


def _config(**kwargs):
    return EnvConfig(
        render_mode="rgb_array",
        action_profile_id="discrete30_v1",
        scene_library_enabled=False,
        **kwargs,
    )


def _trajectory(steps=30):
    env = CarlaBEV(_config(autopilot_info=True))
    _, info = env.reset(seed=3, options=_options())
    states = []
    for _ in range(steps):
        _, _, terminated, truncated, info = env.step(info["autopilot"]["action"])
        states.append((tuple(env.map.hero.state_m), info["autopilot"]["action"]))
        if terminated or truncated:
            break
    env.close()
    return states


def test_reference_actions_are_deterministic():
    assert _trajectory() == _trajectory()


def test_reference_actions_are_identical_across_processes():
    code = "from test_autopilot import _trajectory; print(repr(_trajectory()))"
    runs = [
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()[-1]
        for _ in range(2)
    ]
    assert runs[0] == runs[1]


@pytest.mark.parametrize("scenario", ["jaywalk", "lead_brake", "red_light_runner"])
def test_actions_ignore_scenario_behaviour_internals(scenario):
    env = CarlaBEV(_config())
    env.reset(
        seed=1,
        options=build_scenario_config_options(
            ScenarioConfigReset(scenario_id=scenario, trigger_mode="reactive")
        ),
    )
    policy = Autopilot()
    policy.reset(env)
    for _ in range(20):
        env.step(policy.act(env))
    waited = policy._waited_s, policy._index
    expected = policy.act(env)
    actors = env.map.actor_manager.actors
    hidden = []
    for actor in actors.get("vehicle", []) + actors.get("pedestrian", []):
        hidden.append((actor, actor.behavior))
        actor.behavior = None
    policy._waited_s, policy._index = waited
    assert np.array_equal(policy.act(env), expected)
    for actor, behavior in hidden:
        actor.behavior = behavior
    env.close()


def test_info_absent_by_default():
    env = CarlaBEV(_config())
    _, info = env.reset(seed=3, options=_options())
    assert "autopilot" not in info
    env.close()


def test_info_in_vector_env():
    envs = gym.vector.SyncVectorEnv(
        [lambda: CarlaBEV(_config(autopilot_info=True)) for _ in range(2)]
    )
    _, info = envs.reset(seed=[1, 2], options=_options())
    actions = info["autopilot"]["action"]
    assert actions.shape == (2,)
    _, _, _, _, info = envs.step(actions)
    assert info["autopilot"]["constraint"].shape == (2,)
    envs.close()


def test_info_is_json_serialisable():
    env = CarlaBEV(_config(autopilot_info=True))
    _, info = env.reset(seed=3, options=_options())
    json.dumps(info["autopilot"])
    env.close()


@pytest.mark.parametrize(
    "extra",
    [
        ["--control", "autopilot"],
        ["--control", "policy", "--policy", "CarlaBEV.policies:Autopilot"]
        + ["--action-profile", "discrete30_v1"],
    ],
)
def test_run_sim_drives_with_a_policy(extra):
    args = ["--render", "rgb_array", "--episodes", "1", "--no-log"]
    args += ["--no-scene-library", "--max-episode-duration-s", "3"]
    assert run_sim.main(args + extra) == 0


@pytest.mark.parametrize("control", ["manual", "idle", "forward"])
def test_run_sim_rejects_action_profile_for_fixed_action_ids(control):
    args = ["--control", control, "--action-profile", "discrete30_v1"]
    with pytest.raises(SystemExit, match="action-profile"):
        run_sim.main(args + ["--render", "human", "--no-log"])
