# Autopilot

A deterministic, privileged rule-based driving policy for the ego.

```python
from CarlaBEV.policies import Autopilot, AutopilotConfig

policy = Autopilot(AutopilotConfig())
env.reset(seed=0, options=options)
policy.reset(env.unwrapped)
env.step(policy.act(env.unwrapped))
```

With `EnvConfig(autopilot_info=True)`, `reset` and `step` add `info["autopilot"]`
(`action`, `action_continuous`, `constraint`, `target_speed_mps`, `conflict_npc_id`):
the reference action for the next decision, available inside vector environments.
The policy keeps its state from what it observes, whatever action was executed.

```
carlabev autopilot rollout --preset medium --episodes 100
```

## Watching a policy

```
carlabev run sim --control autopilot --window-size 768 --display-fps 60
carlabev run sim --control autopilot --reset-mode scenario --scenario-id jaywalk --trigger-mode reactive
carlabev run sim --control autopilot --render rgb_array --record-video runs/videos --episodes 2
carlabev run sim --control policy --policy my_pkg.policies:load_model
```

`--policy MODULE:FACTORY` calls `FACTORY()` and expects `reset(env)` and
`act(env)`, returning an action of the env's action space. A learned model needs an
adapter that builds its own observation stack from `env`. `--size` is the
observation raster; `--window-size` only scales the window. Q closes the window.

## Rules

| Constraint | Meaning |
|---|---|
| `free` | speed limit |
| `curve` | lateral-acceleration bound on the route curvature |
| `visibility` | stopping distance fits inside the perception range |
| `lead`, `signal`, `yield` | the traffic rules of background vehicles (IDM, stop lines, junction right-of-way) |
| `conflict`, `pedestrian` | constant-velocity prediction meets the ego's path along its route |
| `emergency` | full brake for a conflict that comfortable braking cannot avoid |

## Perception

The policy reads the ego route, the pose, velocity and footprint of actors, signal
states and junction zones. It never reads scenario behaviour internals. Actors and
stop lines outside a heading-up square of half side `perception_range_m` are
ignored; the default is the BEV extent (32 m at 0.5 m/px).

## Parameters

| Parameter | Default | Unit |
|---|---|---|
| `target_speed_mps` | scene speed limit | m/s |
| `perception_range_m` | BEV extent | m |
| `use_signals` | true | |
| `lat_accel_max_mps2` | 2.0 | m/s² |
| `comfort_decel_mps2` | 3.0 | m/s² |
| `speed_gain` | 1.0 | 1/s |
| `reaction_time_s` | 0.3 | s |
| `conflict_horizon_s` | 4.0 | s |
| `conflict_margin_m` | 0.3 | m |
| `conflict_stop_buffer_m` | 1.0 | m |
| `emergency_ttc_s` | 1.5 | s |

## Action mapping

Steering, throttle and brake invert the ego model, ignoring its first-order lags.
For discrete profiles:

1. A braking action is chosen when the wanted deceleration exceeds half of `comfort_decel_mps2`; otherwise only non-braking actions are considered.
2. Below 1 m/s with throttle wanted, zero-throttle actions are excluded.
3. The action minimising `2 |steer error| + |gas error|` is taken; ties go to the lowest index.

`discrete30_v1` has a single braking action (full brake, no steering), so any braking
in that profile is at the ego's maximum.

## Limitations

- No lane changes or overtaking: a stationary vehicle in the ego lane blocks the ego.
- Turns across oncoming traffic are not modelled by the right-of-way rules.
- Parameters are not yet calibrated on frozen scene splits.
