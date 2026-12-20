import math

from CarlaBEV.envs.geometry import speed_mps_to_surface
from CarlaBEV.src.actors.hero import DiscreteAgent
from CarlaBEV.src.units import EgoPhysics, UnitContract


def _make_agent(
    initial_speed_mps: float = 0.0, units: UnitContract | None = None
) -> DiscreteAgent:
    route = ([0.0, 10.0, 20.0], [0.0, 0.0, 0.0])
    return DiscreteAgent(
        route=route,
        window_size=128,
        initial_speed=speed_mps_to_surface(initial_speed_mps),
        target_speed=speed_mps_to_surface(max(initial_speed_mps, 1.0)),
        units=units,
    )


def test_speed_helpers_report_surface_and_metric_units():
    agent = _make_agent(initial_speed_mps=12.0)

    assert math.isclose(agent.speed_surface, speed_mps_to_surface(12.0), rel_tol=1e-6)
    assert math.isclose(agent.speed_mps, 12.0, rel_tol=1e-6)


def test_steering_authority_uses_metric_speed_and_stays_above_floor_at_city_speed():
    agent = _make_agent(initial_speed_mps=5.0)

    delta = agent.steering(1.0)

    assert math.degrees(delta) > agent.min_action_steer_deg
    assert math.isclose(math.degrees(delta), 32.0 / (1.0 + 0.18 * 5.0), rel_tol=1e-6)


def test_steering_floor_occurs_near_real_driving_speed():
    agent = _make_agent(initial_speed_mps=12.5)

    delta = agent.steering(1.0)

    assert math.isclose(math.degrees(delta), agent.min_action_steer_deg, rel_tol=1e-6)


def test_brake_scaling_uses_metric_speed():
    # Default calibration keeps full dissipative braking down to rest.
    default_slow = _make_agent(initial_speed_mps=2.0)
    default_fast = _make_agent(initial_speed_mps=8.0)
    assert math.isclose(
        default_slow.brake(1.0), default_slow.max_brake_mps2, rel_tol=1e-6
    )
    assert math.isclose(
        default_fast.brake(1.0), default_fast.max_brake_mps2, rel_tol=1e-6
    )

    # Configurable low-speed taper still scales by metric speed.
    tapered = UnitContract(ego=EgoPhysics(brake_low_speed_floor=0.3))
    slow_agent = _make_agent(initial_speed_mps=2.0, units=tapered)
    fast_agent = _make_agent(initial_speed_mps=8.0, units=tapered)

    slow_brake = slow_agent.brake(1.0)
    fast_brake = fast_agent.brake(1.0)

    assert slow_brake < fast_brake
    assert math.isclose(slow_brake, slow_agent.max_brake_mps2 * 0.4, rel_tol=1e-6)
    assert math.isclose(fast_brake, fast_agent.max_brake_mps2, rel_tol=1e-6)


def test_longitudinal_resistance_is_explicit_and_shared():
    agent = _make_agent(initial_speed_mps=10.0)

    resistance = agent.longitudinal_resistance_accel()

    expected = agent.rolling_resistance_mps2 + agent.aero_drag_coeff * (10.0**2)
    assert math.isclose(resistance, expected, rel_tol=1e-6)
