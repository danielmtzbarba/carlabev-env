"""Autopilot corner speeds must respect the ego's speed-dependent steering limit.

The lateral-acceleration profile alone plans tight corners faster than the ego
can steer them, and the ego runs wide. The planned speed is capped where a
fraction of the steering limit still covers the corner, and the speed target
looks far enough ahead that the proportional speed command does not lag it.
"""

import math

import numpy as np
import pytest

from CarlaBEV.config import (
    EnvConfig,
    RandomNavigationReset,
    build_random_navigation_options,
)
from CarlaBEV.envs import CarlaBEV
from CarlaBEV.policies import Autopilot, AutopilotConfig
from CarlaBEV.src.control.autopilot import (
    MIN_CURVE_SPEED_MPS,
    _heading_and_curvature,
    steering_speed_cap,
)

EGO = dict(
    wheelbase_m=2.9,
    steer_max_deg=32.0,
    steer_min_deg=10.0,
    steer_speed_scale_per_mps=0.18,
)
CORNER_RADIUS_M = 20.0
# no_traffic routes with a 5.9-6.1 m corner that the lateral-acceleration
# profile alone planned about 2 m/s faster than the ego can steer.
TIGHT_CORNER_SEEDS = (29, 43)


def _limit_deg(v):
    return min(max(32.0 / (1.0 + 0.18 * v), 10.0), 32.0)


@pytest.mark.parametrize(
    ("radius_m", "fraction", "expected_mps"),
    [(6.0, 1.0, 1.34), (6.0, 0.9, 0.65), (7.0, 0.9, 1.55), (10.0, 0.9, 4.34)],
)
def test_steering_speed_cap_values(radius_m, fraction, expected_mps):
    cap = steering_speed_cap([1.0 / radius_m], fraction=fraction, **EGO)
    assert cap[0] == pytest.approx(expected_mps, abs=0.01)


@pytest.mark.parametrize("radius_m", [6.0, 8.0, 12.0])
def test_cap_uses_exactly_the_allowed_share_of_steering(radius_m):
    v = steering_speed_cap([1.0 / radius_m], fraction=0.9, **EGO)[0]
    needed = math.degrees(math.atan(2.9 / radius_m))
    assert 0.9 * _limit_deg(v) == pytest.approx(needed, rel=1e-9)


def test_straight_and_gentle_curves_are_not_limited():
    # A straight, and a curve the 10 deg minimum limit already covers.
    cap = steering_speed_cap([0.0, 1.0 / 100.0], fraction=0.9, **EGO)
    assert np.all(np.isinf(cap))


def test_corner_beyond_full_lock_gets_zero():
    # 4 m needs 35.9 deg, more than 0.9 * 32 deg at any speed.
    assert steering_speed_cap([1.0 / 4.0], fraction=0.9, **EGO)[0] == 0.0


def _env(profile="continuous_gsb_v1"):
    mode = "continuous" if profile.startswith("continuous") else "discrete"
    return CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            action_mode=mode,
            action_profile_id=profile,
            scene_library_enabled=False,
        )
    )


def _reset(env, seed):
    env.reset(
        seed=seed,
        options=build_random_navigation_options(
            RandomNavigationReset(difficulty_preset_id="no_traffic")
        ),
    )


@pytest.mark.parametrize("seed", TIGHT_CORNER_SEEDS)
def test_planned_speed_never_exceeds_steerable_speed(seed):
    env = _env()
    try:
        _reset(env, seed)
        autopilot = Autopilot(AutopilotConfig(steer_authority_fraction=0.9))
        autopilot.reset(env)
        x, y, _, cap = autopilot._path
        _, curvature = _heading_and_curvature(x, y)
        hero = env.map.hero
        steerable = steering_speed_cap(
            curvature,
            wheelbase_m=hero.L,
            steer_max_deg=hero.max_action_steer_deg,
            steer_min_deg=hero.min_action_steer_deg,
            steer_speed_scale_per_mps=hero.steer_speed_scale_mps,
            fraction=0.9,
        )
        allowed = np.maximum(steerable, MIN_CURVE_SPEED_MPS)
        assert np.all(cap <= allowed + 1e-9)
        assert np.all(cap >= MIN_CURVE_SPEED_MPS - 1e-9)
    finally:
        env.close()


def _max_corner_deviation_m(env, autopilot):
    x, y, _, _ = autopilot._path
    _, curvature = _heading_and_curvature(x, y)
    corner = np.abs(curvature) > 1.0 / CORNER_RADIUS_M
    hero = env.map.hero
    worst = 0.0
    while True:
        _, _, terminated, truncated, info = env.step(autopilot.act(env))
        i = min(autopilot._index, len(corner) - 1)
        if corner[i]:
            lo, hi = max(i - 5, 0), min(i + 6, len(x))
            gap = np.hypot(x[lo:hi] - hero.x_m, y[lo:hi] - hero.y_m)
            worst = max(worst, float(np.min(gap)))
        if terminated or truncated:
            return worst, info["reward"].get("cause")


@pytest.mark.parametrize("profile", ["continuous_gsb_v1", "discrete30_v1"])
@pytest.mark.parametrize("seed", TIGHT_CORNER_SEEDS)
def test_autopilot_stays_on_route_in_tight_corners(profile, seed):
    # Before the steering limit and the look-ahead fix the ego ran 1.7-2.8 m
    # wide in these corners; with them it stays within about 0.6 m.
    env = _env(profile)
    try:
        _reset(env, seed)
        autopilot = Autopilot()
        autopilot.reset(env)
        worst, cause = _max_corner_deviation_m(env, autopilot)
        assert cause == "success"
        assert worst < 1.0
    finally:
        env.close()


def _standing_hero():
    env = _env("discrete30_v1")
    _reset(env, TIGHT_CORNER_SEEDS[0])
    return env, env.map.hero


def test_small_wanted_acceleration_from_rest_gets_throttle():
    # A 0.5 m/s corner target from rest wants ~0.5 m/s^2 (throttle ~0.11);
    # rounding that to a no-throttle action left the ego standing forever.
    from CarlaBEV.config.action_profiles import get_action_profile_spec

    env, hero = _standing_hero()
    try:
        hero.v_mps = 0.0
        actions = get_action_profile_spec("discrete30_v1").discrete_actions
        chosen = actions[
            Autopilot()._nearest_discrete(
                actions, [0.11, 1.0, 0.0], hero, accel_mps2=0.5
            )
        ]
        assert chosen[0] > 0.0
    finally:
        env.close()


def test_settling_near_rest_does_not_force_throttle():
    # Rolling resistance gives a small positive throttle while the autopilot
    # is settling (wanting slight deceleration); that must not force throttle.
    from CarlaBEV.config.action_profiles import get_action_profile_spec

    env, hero = _standing_hero()
    try:
        hero.v_mps = 0.3
        actions = get_action_profile_spec("discrete30_v1").discrete_actions
        chosen = actions[
            Autopilot()._nearest_discrete(
                actions, [0.02, 0.0, 0.0], hero, accel_mps2=-0.1
            )
        ]
        assert chosen[0] == 0.0
    finally:
        env.close()


@pytest.mark.parametrize("profile", ["continuous_gsb_v1", "discrete30_v1"])
def test_autopilot_does_not_stall_in_tight_town02_corner(profile):
    # Town02, 100-250 m, no traffic, seed 2: the corner caps the plan at the
    # 0.5 m/s floor. The discrete autopilot used to stop there for good.
    mode = "continuous" if profile.startswith("continuous") else "discrete"
    env = CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            action_mode=mode,
            action_profile_id=profile,
            scene_library_enabled=False,
            map_name="Town02",
            signals_enabled=True,
            max_episode_duration_s=120.0,
        )
    )
    try:
        options = build_random_navigation_options(
            RandomNavigationReset(difficulty_preset_id="no_traffic")
        )
        options["route_dist_range"] = [100, 250]
        env.reset(seed=2, options=options)
        autopilot = Autopilot()
        autopilot.reset(env)
        while True:
            _, _, terminated, truncated, _ = env.step(autopilot.act(env))
            if terminated or truncated:
                break
        assert not truncated
    finally:
        env.close()
