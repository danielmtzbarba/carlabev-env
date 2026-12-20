"""UNITS / steering: calibrated speed-dependent envelope and dt-invariant first-order lag.

Expected: target delta_deg = clamp(32 / (1 + 0.18 |v|), 10, 32) with max_steer_deg = 35;
zero target when stationary; first-order steering lag tau = 0.1 s (0.0 disables lag);
minimum turning radius < 5.5 m at crawl to negotiate Town01 6.0 m corners.
"""

from __future__ import annotations

import math

import pytest

from CarlaBEV.config import EnvConfig
from CarlaBEV.src.sim_time import TimeConfig
from CarlaBEV.src.units import EgoPhysics, UnitContract

from physics_time_helpers import make_ego


@pytest.mark.parametrize(
    "speed_mps,expected_deg",
    [
        (0.5, 32.0 / 1.09),
        (1.0, 32.0 / 1.18),
        (5.0, 32.0 / 1.90),
        (10.0, 32.0 / 2.80),
        (20.0, 10.0),
    ],
)
def test_steering_authority_curve(speed_mps, expected_deg):
    ego = make_ego(speed_mps)
    assert math.isclose(math.degrees(ego.steering(1.0)), expected_deg, rel_tol=1e-9)


def test_steering_is_zero_when_stationary():
    assert make_ego(0.0).steering(1.0) == 0.0


def test_steering_parameters_and_turning_radius():
    ego = make_ego(0.5)
    assert ego.min_action_steer_deg == 10.0
    assert ego.max_action_steer_deg == 32.0
    assert ego.steer_speed_scale_mps == 0.18
    assert math.isclose(math.degrees(ego.max_steer), 35.0, rel_tol=1e-9)
    assert ego.steer_response_tau_s == 0.1
    # Minimum turning radius at crawl fits well inside Town01's 6.0 m corner radius.
    r_min = ego.L / math.tan(ego.steering(1.0))
    assert r_min < 5.5, r_min


def test_steering_lag_is_first_order_and_zero_tau_is_instantaneous():
    ego_lag = make_ego(5.0)
    target = ego_lag.steering(1.0)
    ego_lag.physics_step(gas=0.0, steer=1.0, brake=0.0)
    assert math.isclose(ego_lag.delta, 0.5 * target, rel_tol=1e-9)
    assert math.isclose(
        ego_lag.last_control["applied_delta"], 0.5 * target, rel_tol=1e-9
    )

    # tau = 0.0 disables steering lag cleanly.
    units_no_lag = UnitContract.from_env_config(
        EnvConfig(render_mode="rgb_array", ego_steer_response_tau_s=0.0)
    )
    ego_inst = make_ego(5.0, units=units_no_lag)
    target_inst = ego_inst.steering(1.0)
    ego_inst.physics_step(gas=0.0, steer=1.0, brake=0.0)
    assert math.isclose(ego_inst.delta, target_inst, rel_tol=1e-9)


def test_steering_lag_converges_with_dt():
    """First-order steering step response at t = 0.2 s converges as dt -> 0."""
    deltas = {}
    for dt in (0.1, 0.05, 0.025):
        ego = make_ego(5.0, units=UnitContract(time=TimeConfig(dt)))
        for _ in range(int(round(0.2 / dt))):
            ego.physics_step(gas=0.0, steer=1.0, brake=0.0)
        deltas[dt] = ego.delta
    err_coarse = abs(deltas[0.1] - deltas[0.025])
    err_fine = abs(deltas[0.05] - deltas[0.025])
    assert err_fine < err_coarse
    assert err_coarse < 0.04


def test_ego_physics_steer_response_alpha():
    phys = EgoPhysics(steer_response_tau_s=0.1)
    assert math.isclose(phys.steer_response_alpha(0.1), 0.5, rel_tol=1e-12)
    assert math.isclose(phys.steer_response_alpha(0.05), 1.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(
        EgoPhysics(steer_response_tau_s=0.0).steer_response_alpha(0.1), 1.0
    )
