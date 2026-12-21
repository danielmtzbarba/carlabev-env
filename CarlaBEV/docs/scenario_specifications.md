# Scenario Specifications

The public scenario catalog is defined in
[specs.py](../src/scenes/scenarios/specs.py). Discover families with
`CarlaBEV.scenarios.list_scenario_ids()` and inspect their parameter metadata with
`get_scenario_spec()`. The catalog supplies defaults for the Scene Designer and
presets; direct procedural samplers can choose randomized fallbacks when values
are omitted. These are different sources of defaults.

Speeds are in meters/second, time values in seconds, and gaps/offsets in meters.
Time parameters are evaluated on the simulation clock: a delay of `T` seconds
fires at the first physics step whose end-of-step time reaches `T` (exactly,
not one step late). Scripted vehicles receive routes sized from
`speed x 12 s` plus cruise-and-stopping distance (`scripted_route_length_m`),
so timed behaviours play out kinematically; pedestrians use a walker model and
wait at rest before crossing. See
[Simulation Clock And Unit Contract](simulation_clock_and_units.md).
The optional `anchor_x` and `anchor_y` overrides are map-specific surface
coordinates of the raster declared by `anchor_frame_size` (default 128, the
frame all legacy assets use); the scenario converts them to the active `size`.
Procedural default anchors are raw-frame (1024 px) constants. Authored scene
files may declare `"frame": {"kind": "surface", "size": N}`; untagged files are
128-px. See [Geometry And Metric Frame](geometry_and_metric_frame.md).

## Trigger modes (`trigger_mode`)

All three procedural scenario families (`jaywalk`, `lead_brake`,
`red_light_runner`) and authored scenes accept `trigger_mode`:

- **`"non_reactive"` (default):** Open-loop time-based hazard activation
  (`AtTimeS`) with `reacts_to_ego=False` on scenario background traffic
  (overridable via `background_reacts_to_ego`). Every NPC follows the same
  trajectory regardless of ego actions while still obeying traffic signals and
  NPC-to-NPC rules. Preserves legacy behaviour bit-for-bit.
- **`"reactive"`:** Ego-triggered hazard activation with `reacts_to_ego=True` on
  background traffic:
  - `jaywalk` triggers curb departure via `AnyOf(EgoTimeToLineBelowS, EgoNearLineM)`
    across the full road-width crosswalk line segment, so lane offsets or lateral
    swerves cannot bypass the trigger zone.
  - `lead_brake` triggers braking via `EgoTimeHeadwayBelowS` (with wider seeded
    `lead_gap` in `[16, 24] m` and a normal IDM rear follower at level 3).
  - `red_light_runner` launches from rest via `AnyOf(EgoTimeToLineBelowS, EgoNearLineM)`
    against a world-fixed junction crossing line perpendicular to ego's approach.

Each episode reports `info["scenario"]["trigger_mode"]` and
`episode_info["hazard"] = {npc_id, trigger_mode, fired, trigger_t_s?}`
(`CarlaBEV.contracts.HazardInfo`).

## Jaywalk (`jaywalk`)

Implemented in [jaywalk.py](../src/scenes/scenarios/jaywalk.py). A pedestrian
crosses ahead of ego. Level 1 crosses, level 2 stops mid-road, level 3 stops and
returns, and level 4 uses the return behavior and adds a rear vehicle.

| Parameter | Catalog default | Meaning |
| --- | --- | --- |
| `ego_speed` | `12.0` | Ego target speed in m/s. The procedural sampler falls back to a uniform value in `[8, 14)` when omitted. |
| `cross_delay` | `1.5` | Delay before the pedestrian starts crossing, in seconds. |
| `pedestrian_speed` | `1.6` | Pedestrian target speed in m/s. This is the scenario option; `target_speed` is an actor-constructor argument. |
| `cross_offset` | `0.0` | Lateral crossing offset in meters. |
| `yield_duration` | `1.2` | Timing parameter for stop-and-return behavior, in seconds. |
| `rear_gap` | `5.0` | Rear vehicle spacing in meters at level 4. |
| `rear_speed` | `10.0` | Rear vehicle target speed in m/s at level 4. |
| `gap_accept_s` | unset | Optional gap acceptance (TTC in seconds): the pedestrian leaves the curb only when no approaching vehicle (incl. ego) would arrive within it. Unset/0 = jaywalk on the timer. |
| `trigger_mode` | `"non_reactive"` | `"non_reactive"` (time-based curb departure) or `"reactive"` (ego-to-crosswalk line-segment trigger). |
| `background_reacts_to_ego` | mode-dependent | Whether non-hazard scenario vehicles react to ego (`False` in `non_reactive`, `True` in `reactive`). |

## Lead brake (`lead_brake`)

Implemented in [lead_brake.py](../src/scenes/scenarios/lead_brake.py). Level 1
introduces a braking lead vehicle, level 2 adds adjacent/oncoming traffic, and
level 3 adds a rear vehicle with braking behavior.

| Parameter | Catalog default | Meaning |
| --- | --- | --- |
| `ego_speed` | `12.0` | Ego target speed in m/s; the procedural fallback is uniform in `[8, 16)`. |
| `lead_gap` | `7.5` | Initial lead gap in meters. |
| `lead_speed` | `12.0` | Lead vehicle target speed in m/s. |
| `brake_delay` | `2.5` | Time when the lead braking behavior activates, in seconds. |
| `brake_strength` | `4.0` | Target-speed reduction rate in m/s². The rate is fed forward to the lead's speed loop, so the realised deceleration matches the request up to the vehicle's own limit (`3.5 m/s²` plus passive resistance). |
| `left_speed` | `14.0` | Adjacent vehicle target speed in m/s at levels 2 and 3. |
| `rear_gap` | `5.0` | Rear spacing in meters at level 3. |
| `rear_speed` | `10.0` | Rear vehicle target speed in m/s at level 3. |
| `rear_brake_delay` | `3.0` | Time when the rear braking behavior activates, in seconds (`non_reactive` mode; in `reactive` mode the level 3 rear vehicle acts as a standard IDM follower). |
| `trigger_mode` | `"non_reactive"` | `"non_reactive"` (timed brake) or `"reactive"` (`EgoTimeHeadwayBelowS` with wider initial `lead_gap`). |
| `background_reacts_to_ego` | mode-dependent | Whether non-hazard scenario vehicles react to ego (`False` in `non_reactive`, `True` in `reactive`). |

## Red-light runner (`red_light_runner`)

Implemented in [red_light_running.py](../src/scenes/scenarios/red_light_running.py).
The catalog supports level 1. Ego has green while a perpendicular adversary
approaches on red. The scenario selects map-specific intersection geometry and
creates semantic traffic-light stop-line markers.

| Parameter | Catalog default | Meaning |
| --- | --- | --- |
| `ego_speed` | `10.0` | Ego target speed in m/s. When omitted with a seeded reset, sampled uniformly in `[8.0, 14.0]`. |
| `adv_speed` | `16.0` | Adversary target speed in m/s. When omitted with a seeded reset, sampled uniformly in `[10.0, 16.0]`. |
| `intersection_index` | seeded (catalog default `11`) | Requested index in the scenario's Town01 T-junction catalog. When omitted with a seeded reset, sampled across all 12 clean zero-separation Town01 T-junctions (`idx ∈ {2..13}`); explicit `intersection_index` or `anchor_*` pins the intersection. |
| `trigger_mode` | `"non_reactive"` | `"non_reactive"` (open-loop timed launch matched to nominal arrival) or `"reactive"` (launch from rest when ego approaches the junction crossing line). |

The stop lines control the approaching headings (`controls_heading`), and the
adversary is flagged `obeys_signals=False`, `yields_at_junctions=False` and
runs `RedLightRunnerBehavior` (`behavior="red_light_runner"`) so it runs the
red under the traffic rules and is protected as a scripted actor by the
variation layer; a compliant copy stops before the line. Town01 has only
T-junctions, so the adversary's route turns at the junction with an extended
exit leg (`end_target_m = 80 m`) to avoid premature end-of-route deceleration
(S-03 in the findings register).

## Traffic-rule fields in authored scenes (Phase 4)

| Actor | Field | Meaning |
| --- | --- | --- |
| `vehicle` | `"obeys_signals": false` | ignore red/yellow stop lines |
| `vehicle` | `"yields_at_junctions": false` | ignore junction right-of-way |
| `vehicle` / `pedestrian` | `"reacts_to_ego": false` | exclude ego from car-following, junction yielding, and gap acceptance while preserving signals and NPC-to-NPC rules |
| `vehicle` / `pedestrian` | `"role": "hazard"` | mark the actor as the scenario's primary hazard for `episode_info["hazard"]` telemetry |
| `vehicle` / `pedestrian` | `"behavior": {"type": "fsm", "initial": ..., "states": {...}}` | inline state machine (see [traffic_rules_and_behaviors.md](traffic_rules_and_behaviors.md)) |
| top-level scene | `"trigger_mode": "non_reactive" \| "reactive"` | default trigger mode recorded in `info["scenario"]["trigger_mode"]` (overridable via reset options) |
| `pedestrian` | `"behavior": {"type": "cross", "params": {"gap_accept_s": 2.5}}` | gap acceptance on the jaywalk behaviours |
| `traffic_light` | `"controls_heading": "north"` | travel direction the light applies to (`north`/`south`/`east`/`west`); omitted = decorative |
| `traffic_light` | `"cycle": {"green_s": 10, "yellow_s": 3, "red_s": 13, "offset_s": 0}` | fixed-time phase plan evaluated on the scene clock; omitted = static `signal_state` |

## Reset and authoring interfaces

Use `ScenarioConfigReset` for a family and parameter overrides,
`ScenarioPresetReset` for a named preset, or `AuthoredSceneReset` for a JSON file.
`build_reset_options()` supports all three, as well as random navigation.
For example, the following constructs options without starting a simulator:

```python
from CarlaBEV.config import ScenarioConfigReset, build_reset_options

options = build_reset_options(ScenarioConfigReset(
    scenario_id="jaywalk",
    level=2,
    parameters={"ego_speed": 12.0, "pedestrian_speed": 1.6, "cross_delay": 1.5},
))
assert options["scene"] == "jaywalk"
assert options["pedestrian_speed"] == 1.6
```

Authored scenario-config JSON and explicit actor-layout JSON are both supported.
Discover packaged files with `CarlaBEV.scenarios.list_authored_scene_paths()`
rather than assuming a working-directory-relative asset path. Schema acceptance
does not validate every scenario-specific parameter combination; spawn
validation may reject invalid geometry at reset. See
[Public Integration API](downstream_integration_api.md) for reset and information
payload contracts and [Debugging And Diagnostics](debugging_and_diagnostics.md)
for interactive inspection.
