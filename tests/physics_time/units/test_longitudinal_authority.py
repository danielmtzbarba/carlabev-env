"""UNITS / longitudinal: throttle, dissipative brake, resistance, speed ceiling, and filter.

Expected: full throttle 4.5 m/s^2; full dissipative brake 6.0 m/s^2 down to rest
(never reverses); physical velocity ceiling 20.0 m/s decoupled from road speed limit;
resistance 0.05 + 0.002 v^2; first-order filter tau = 0.1 s (alpha = 0.5 at dt = 0.1 s).
"""

from __future__ import annotations

import math

import pytest

from CarlaBEV.config import EnvConfig
from CarlaBEV.src.sim_time import TimeConfig
from CarlaBEV.src.units import EgoPhysics, UnitContract

from physics_time_helpers import LEAD_BRAKE_OPTIONS, RASTER_SIZES, make_ego


def test_full_throttle_acceleration_is_documented_value():
    ego = make_ego(5.0)
    assert math.isclose(ego.accelerate(1.0), 4.5, rel_tol=1e-9)
    assert ego.accelerate(-1.0) == 0.0


def test_brake_authority_at_default_raster_is_calibrated_value():
    ego = make_ego(10.0, window_size=128)
    assert math.isclose(ego.max_brake_mps2, 6.0, rel_tol=1e-9)
    assert math.isclose(ego.brake(1.0), 6.0, rel_tol=1e-9)


def test_brake_full_authority_at_low_speed_by_default_and_configurable_floor():
    assert math.isclose(make_ego(2.0).brake(1.0), 6.0, rel_tol=1e-9)
    assert math.isclose(make_ego(0.5).brake(1.0), 6.0, rel_tol=1e-9)
    tapered = UnitContract(
        ego=EgoPhysics(brake_decel_mps2=6.0, brake_low_speed_floor=0.3)
    )
    assert math.isclose(
        make_ego(2.0, units=tapered).brake(1.0), 6.0 * 0.4, rel_tol=1e-9
    )
    assert math.isclose(
        make_ego(0.5, units=tapered).brake(1.0), 6.0 * 0.3, rel_tol=1e-9
    )


def test_holding_brake_from_rest_never_reverses():
    ego = make_ego(0.0)
    x0, y0 = ego.x_m, ego.y_m
    for _ in range(50):
        ego.physics_step(gas=0.0, steer=0.0, brake=1.0)
        assert ego.v_mps == 0.0
        assert ego.acc >= 0.0
        assert math.isclose(ego.x_m, x0, abs_tol=1e-12)
        assert math.isclose(ego.y_m, y0, abs_tol=1e-12)


def test_simultaneous_gas_and_full_brake_from_rest_holds_ego_stopped():
    ego = make_ego(0.0)
    x0, y0 = ego.x_m, ego.y_m
    for _ in range(20):
        ego.physics_step(gas=1.0, steer=0.0, brake=1.0)
        assert ego.v_mps == 0.0
        assert math.isclose(ego.x_m, x0, abs_tol=1e-12)
        assert math.isclose(ego.y_m, y0, abs_tol=1e-12)


def test_braking_from_speed_stops_monotonically_within_carla_envelope():
    ego = make_ego(35.0 / 3.6)  # 9.72 m/s (Town01 speed limit)
    x0 = ego.x_m
    prev_v = ego.v_mps
    stop_step = None
    for k in range(1, 50):
        ego.physics_step(gas=0.0, steer=0.0, brake=1.0)
        assert 0.0 <= ego.v_mps <= prev_v + 1e-12
        prev_v = ego.v_mps
        if ego.v_mps == 0.0 and stop_step is None:
            stop_step = k
    assert stop_step is not None
    stop_time_s = stop_step * ego.dt
    stop_dist_m = ego.x_m - x0
    assert 1.2 <= stop_time_s <= 2.2, stop_time_s
    assert 6.5 <= stop_dist_m <= 11.0, stop_dist_m
    assert ego.v_mps == 0.0


def test_full_throttle_exceeds_road_speed_limit_up_to_physical_ceiling():
    ego = make_ego(5.0, target_speed_mps=9.72)
    for _ in range(100):
        ego.physics_step(gas=1.0, steer=0.0, brake=0.0)
    assert ego.v_mps > 12.0  # not artificially clamped to 9.72 m/s road speed limit
    assert ego.v_mps <= EgoPhysics().max_speed_mps + 1e-9
    assert math.isclose(ego.v_mps, EgoPhysics().max_speed_mps, abs_tol=0.1)


def test_brake_authority_is_independent_of_raster_size():
    """U-01 / ENV-10: brake authority is EgoPhysics.brake_decel_mps2, not raster-scaled."""
    values = {
        size: make_ego(10.0, window_size=size).max_brake_mps2 for size in RASTER_SIZES
    }
    assert all(math.isclose(v, 6.0, rel_tol=1e-9) for v in values.values()), values
    assert EgoPhysics().brake_decel_mps2 == 6.0


def test_longitudinal_authority_is_configurable_through_env_config():
    cfg = EnvConfig(
        render_mode="rgb_array",
        obs_mode="bev_rgb",
        action_mode="continuous",
        ego_brake_decel_mps2=4.0,
        ego_accel_mps2=3.0,
        ego_max_speed_mps=15.0,
        scene_library_enabled=False,
    )
    units = UnitContract.from_env_config(cfg)
    assert (
        units.ego.brake_decel_mps2 == 4.0
        and units.ego.accel_mps2 == 3.0
        and units.ego.max_speed_mps == 15.0
    )
    from CarlaBEV.envs.carlabev import CarlaBEV

    env = CarlaBEV(cfg)
    try:
        env.reset(seed=3, options=LEAD_BRAKE_OPTIONS)
        hero = env.map.hero
        assert math.isclose(hero.max_brake_mps2, 4.0, rel_tol=1e-9)
        assert math.isclose(hero.accelerate(1.0), 3.0, rel_tol=1e-9)
        assert math.isclose(hero.brake(1.0), 4.0, rel_tol=1e-9)
        assert math.isclose(hero.max_speed_mps, 15.0, rel_tol=1e-9)
    finally:
        env.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("ego_brake_decel_mps2", 0.0),
        ("ego_accel_mps2", -1.0),
        ("ego_max_speed_mps", 0.0),
        ("ego_steer_response_tau_s", -0.05),
    ],
)
def test_env_config_rejects_invalid_ego_physics(field, value):
    with pytest.raises(ValueError):
        EnvConfig(render_mode="rgb_array", **{field: value})


def test_longitudinal_resistance_model():
    ego = make_ego(10.0)
    assert math.isclose(
        ego.longitudinal_resistance_accel(), 0.05 + 0.002 * 100.0, rel_tol=1e-9
    )
    ego.v_mps = 0.0
    assert ego.longitudinal_resistance_accel() == 0.0


def test_accel_filter_is_first_order_with_alpha_half():
    ego = make_ego(5.0)
    ego.acc = 0.0
    ego.physics_step(gas=1.0, steer=0.0, brake=0.0)
    target = 4.5 - (0.05 + 0.002 * 25.0)
    assert math.isclose(ego.acc, 0.5 * target, rel_tol=1e-9)


def test_no_raster_scale_in_ego_physics():
    """No rendering quantity may leak into dynamics."""
    ego = make_ego(5.0)
    assert not hasattr(ego, "scale")
    for name in (
        "max_accel_mps2",
        "max_brake_mps2",
        "rolling_resistance_mps2",
        "aero_drag_coeff",
        "max_speed_mps",
        "steer_response_tau_s",
    ):
        assert isinstance(getattr(ego, name), float)


def test_braking_dt_convergence():
    """Monotonic braking stops at consistent distance across dt = 0.1 vs 0.025."""
    dists = {}
    for dt in (0.1, 0.025):
        ego = make_ego(8.0, units=UnitContract(time=TimeConfig(dt)))
        x0 = ego.x_m
        for _ in range(int(round(3.0 / dt))):
            ego.physics_step(gas=0.0, steer=0.0, brake=1.0)
        assert ego.v_mps == 0.0
        dists[dt] = ego.x_m - x0
    assert abs(dists[0.1] - dists[0.025]) < 0.7, dists
