# Ego Kinematics

This document describes the current ego-motion model used by CarlaBEV.

## Model

The ego vehicle uses a kinematic bicycle update implemented in [state.py](../src/control/state.py) and driven through [hero.py](../src/actors/hero.py).

Canonical runtime state:

- `x_m`: world x-position in meters
- `y_m`: world y-position in meters
- `yaw`: heading in radians
- `v_mps`: longitudinal speed in meters/second

Compatibility exports:

- `state`: legacy surface-frame `[x_surface, y_surface, yaw, v_surface]`
- `state_m`: canonical metric `[x_m, y_m, yaw, v_mps]`

Discrete-time update:

`x_{k+1} = x_k + v_k cos(yaw_k) dt`

`y_{k+1} = y_k + v_k sin(yaw_k) dt`

`yaw_{k+1} = yaw_k + (v_k / L) tan(delta_k) dt`

`v_{k+1} = clip(v_k + a_k dt, 0, v_max)`

where:

- `dt` is the physics step from the simulation clock (`EnvConfig.physics_dt`,
  default `0.1 s`); one `env.step()` executes up to `action_repeat` physics
  substeps, ending early at termination or the horizon
- `L = 2.9 m` (`EgoPhysics.wheelbase_m`)
- `delta` is the filtered steering wheel angle command
- `a` is the filtered longitudinal acceleration command
- `v_max = 20.0 m/s` (`EgoPhysics.max_speed_mps`, decoupled from the road speed limit)

Every physical parameter below is sourced from the unit contract
(`UnitContract.ego`, see [Simulation Clock And Unit Contract](simulation_clock_and_units.md));
none depends on the raster size.

## Longitudinal Dynamics

The ego action is mapped to:

- gas
- steer
- brake

Then the simulator computes:

`a_target = a_gas - a_brake - a_resist(v)`

with:

`a_resist(v) = c_roll + c_drag v^2`

and smooths it with a first-order lag of time constant `tau = 0.1 s`:

`a_k = (1 - alpha) a_{k-1} + alpha a_target`, `alpha = dt / (tau + dt)`

(`alpha = 0.5` at the default `dt = 0.1 s`; the response in simulated time does
not depend on the physics step).

Current command limits (`EnvConfig.ego_accel_mps2`, `EnvConfig.ego_brake_decel_mps2`, `EnvConfig.ego_max_speed_mps`):

- full-throttle acceleration: `accel_mps2 = 4.5 m/s^2`
- full-brake deceleration: `brake_decel_mps2 = 6.0 m/s^2` (dissipative, SI)
- applied braking: `max(0, brake) * brake_decel_mps2 * clip(|v| / brake_speed_ref_mps, brake_low_speed_floor, 1.0)`
  with `brake_speed_ref_mps = 5.0` and `brake_low_speed_floor = 1.0` (full authority down to rest)
- physical velocity bounds: `[0.0, max_speed_mps]` with `max_speed_mps = 20.0 m/s` (no reverse gear; decoupled from the `9.72 m/s` road speed limit)

Braking and passive resistance oppose forward motion only: when `v <= 0`,
negative braking/resistance terms do not accelerate the ego backwards, and
speeds at or below `stop_speed_eps_mps = 0.05` while decelerating are snapped to
zero with negative filtered acceleration cleared.

The same explicit longitudinal resistance model is also used by
controller-driven background vehicles so ego and traffic do not rely on
different passive slow-down rules.

## Intended Behavior

The current ego dynamics are designed to support:

- stable route following
- meaningful lane changes and avoidance turns
- lightweight DRL training

They are not intended to model tire slip, load transfer, or high-speed transient behavior.

## Steering Authority

Steering authority is defined in [hero.py](../src/actors/hero.py).

Current limits (`EgoPhysics`):

- `steer_max_deg = 32`
- `steer_min_deg = 10`
- `max_steer_deg = 35` (integrator clamp)
- `steer_response_tau_s = 0.1 s` (first-order actuator lag; `0.0` disables lag)

The target steering angle decreases with speed:

`delta_target_deg = clamp(max_deg / (1 + k |v|), min_deg, max_deg)`

with `k = steer_speed_scale_per_mps = 0.18` (`v` in m/s), and is smoothed by a
dt-invariant first-order filter:

`delta_k = (1 - alpha_s) delta_{k-1} + alpha_s delta_target`, `alpha_s = dt / (tau_s + dt)`.

This yields a minimum turning radius `< 5 m` at crawl (fitting Town01's 6.0 m
corner radii) while keeping normal urban steering within the kinematic bicycle
validity envelope (`a_y <= 0.5 mu g ~ 4.9 m/s^2`).

## Footprint

The default `realistic` ego collision footprint is a rear-axle-referenced
oriented box of `4.5 m x 1.8 m` (`wheelbase = 2.9 m`, centre offset `1.45 m`
ahead of the rear axle); `geometry_profile="legacy"` retains the historical
`1.25 m x 1.25 m` axis-aligned square. See [Actor Geometry](actor_geometry.md).

## Notes

- Internal ego dynamics run in SI units on the shared simulation clock.
- Legacy surface-frame state is still exported for backward compatibility.
- The model uses explicit rolling resistance and quadratic drag rather than multiplicative damping.
- Collision footprint is coarse relative to real vehicle geometry.

## Implementation References

- [state.py](../src/control/state.py)
- [hero.py](../src/actors/hero.py)
- [stanley_controller.py](../src/control/stanley_controller.py)
