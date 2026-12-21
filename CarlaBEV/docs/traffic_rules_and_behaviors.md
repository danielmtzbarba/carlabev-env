# Traffic Rules And Actor Behaviors

Background traffic is driven by two layers, both pure functions of the
simulated state and the scene clock (no accumulated timers, no wall-clock,
no rendering dependency):

1. **Behaviours** — per-actor finite-state machines (`src/actors/behavior/framework.py`)
   that set the *nominal* target speed (cruise, timed brake, wait-then-cross …).
2. **Traffic rules** — a reactive longitudinal policy (`src/actors/traffic_policy.py`)
   that may only *reduce* the behaviour's acceleration: car following (IDM),
   stop lines, junction right-of-way.

The ego is never constrained by either layer; it is perceived by them (B-01) and
its signal compliance is only *observed* (`info["signals"]`).

## Behaviour framework

```
Behavior(states, initial)          State(name, on_enter, each_step, transitions, speed_mps)
  reset(actor)   → initial state, on_enter actions (defines spawn state, e.g. rest at the curb)
  apply(actor, t, dt, other_actors, ego, signals)
      each_step actions → evaluate transitions in order → first firing trigger enters the next
      state (one transition per step; on_enter actions run immediately)
```

| Triggers | Actions |
| --- | --- |
| `AtTimeS(s)` (since behaviour start), `AfterS(s)` (in state), `RouteIndexAtLeast(f)`, `RouteComplete`, `NearPoint`, `EgoWithinM(m)`, `EgoTimeHeadwayBelowS(s, lateral_margin_m, min_ego_speed_mps)`, `EgoNearPointM(point_m, meters)`, `EgoTimeToPointBelowS(point_m, seconds, lateral_margin_m, min_ego_speed_mps)`, `EgoNearLineM(p0_m, p1_m, meters)`, `EgoTimeToLineBelowS(p0_m, p1_m, seconds, min_ego_speed_mps)`, `GapAccepted(min_ttc_s)`, `AllOf`, `AnyOf`, `Always` | `SetTargetSpeed`, `RampSpeed(rate)`, `Stop`, `Retreat`, `SetInitialSpeed`, `SetFlag(name, value)` |

Timers use `time_reached()` / `timer_elapsed()` on the end-of-step time `t`
(C-03 convention): `AfterS(1.0)` fires in the step whose end time is 1.0 s, at
any `physics_dt`. Specs round-trip (`to_spec()` / `Behavior.from_spec()`), and
scenes may author behaviours inline:

```json
{"type": "fsm", "initial": "cruise",
 "states": {"cruise":  {"transitions": [{"trigger": {"type": "at_time_s", "seconds": 2.5}, "to": "braking"}]},
            "braking": {"each_step": [{"type": "ramp_speed", "rate_mps2": -4.0}]}}}
```

Built-ins (`registry.py`): `timed_brake` (`LeadBrakeBehavior`: cruise → braking),
`cross` / `stop_mid` / `yield_return` (jaywalk family: waiting → entering →
yielding|stalled → crossing|retreating → cleared|retreated), and
`red_light_runner` (`RedLightRunnerBehavior`: waiting → running). Each built-in
accepts an optional trigger override (`brake_trigger`, `start_trigger`,
`launch_trigger`) so scenarios can switch between open-loop time triggers and
ego-relative triggers (time headway, world-fixed point, or world-fixed crossing
line segment) without duplicating state-machine logic; custom triggers serialise
as inline FSM specs and round-trip via `behavior_to_spec()` /
`behavior_from_spec()`. The pedestrian behaviours also accept `gap_accept_s`:
with it the pedestrian leaves the curb only when no vehicle (incl. the ego)
heading towards it would arrive within that TTC (`GapAccepted`); `0`/unset keeps
the adversarial "jaywalk regardless".

`actor.behavior_state` exposes the state name (goldens: the lead-brake vehicle
now reports `cruise`/`braking` instead of the old placeholder `idle`). Each
`Behavior` also records `triggered` (`bool`) and `first_transition_t_s`
(`float | None`, simulated time of the first state transition after `reset()`),
which `CarlaBEV` exports in `episode_info["hazard"]` for the scenario's primary
hazard actor.

## Traffic rules (`UnitContract.rules`, `EnvConfig`)

| Switch | Default | Effect |
| --- | --- | --- |
| `car_following` | `"idm"` | IDM on bumper-to-bumper gaps; `"legacy"` = old TTC lookup table (attribution only) |
| `traffic_signals_enabled` | `True` | vehicles stop at red/yellow stop lines controlling their heading |
| `junction_right_of_way_enabled` | `True` | vehicles yield at junction zones |
| `junction_radius_m` | `7.0` | zone radius around each junction centre |

Per-vehicle opt-outs for adversaries and open-loop controls:
`obeys_signals=False`, `yields_at_junctions=False` (scene JSON fields of the
same name; the `red_light_runner` adversary sets both), and
`reacts_to_ego=False` (excludes the ego from that actor's car-following,
junction-yielding, and gap-acceptance observations while preserving traffic
signals and NPC-to-NPC rules).

### Car following — IDM

`a = a_max [1 − (v/v0)^4 − (s*/s)^2]`, `s* = s0 + max(0, vT + v·Δv / (2√(a_max b)))`
(`src/actors/car_following.py`). `s` is the **shape gap** (`geometry.gap_between`
on the oriented bodies; legacy squares or realistic boxes/circles), `v0` the
behaviour's target speed, the lead the nearest actor ahead in the lane corridor
(20 m, ±2.25 m), including pedestrians and the ego. Parameters per generated
speed class:

| class | a_max | b | s0 | T |
| --- | --- | --- | --- | --- |
| slow | 1.5 | 2.0 | 2.5 m | 1.8 s |
| medium (default) | 2.0 | 2.5 | 2.0 m | 1.5 s |
| fast | 2.5 | 3.0 | 1.5 m | 1.2 s |

Wiring: the rule engine returns `min(a_behaviour, a_lead, a_signal, a_yield)`.
With no active constraint the actor uses the unchanged speed loop
`Kp (v_t − v) + a_ff` (free driving is bit-identical to the legacy path); with a
constraint the controller target is set to the current speed and the IDM
acceleration is commanded as feed-forward, clipped to the actor's limits
(2.5 / 3.5 m/s²) and floored so the speed never integrates below zero. Once
nearly at rest within `s0 + 1 m` of a stopped obstacle/stop point the actor
commands a full stop instead of IDM's asymptotic creep.

### Signals

`TrafficLight(controls_heading="north"|"south"|"east"|"west", cycle=SignalCycle)`.
A light controls the vehicles travelling in that direction (within 45°) whose
lateral footprint intersects the strip span; the stop line is a virtual lead at
rest `stop_line_margin_m` (0.5 m) before the strip. Red → stop; yellow → stop
only if `gap ≥ v²/(2b)`; green → ignore. Lights without `controls_heading` are
decorative (legacy authored scenes). `SignalCycle(green_s, yellow_s, red_s,
offset_s)` derives the phase from `t` (`state_at(t)`), so two lights with
complementary offsets form a fixed-time plan; static lights keep their authored
state. Scenario JSON: `"controls_heading": "east"`, `"cycle": {"green_s": 10, "yellow_s": 3, "red_s": 13, "offset_s": 0}`.

Signed stop-line clearance uses the occupied footprint projected onto the
controlled heading. Rear-axle offset, vehicle rotation, dimensions, circles,
and legacy axis-aligned geometry therefore agree with collision geometry.
For an aligned 4.5 m car with its rear axle 10 m before the line, clearance is
6.3 m (front overhang from the reference is 3.7 m). The same signed clearance
feeds braking, yellow-light decisions, and sampled ego crossing counts; a
crossing line remains selected until the rear of the footprint clears it.
This corrects traffic motion and violation timing relative to the previous
centre-assuming calculation. It does not add swept stop-line detection.

### Junction right-of-way

`src/actors/junctions.py` builds circular zones from the canonical vehicle graph:
centre = crossing of the road centrelines (mean x of north–south lane nodes,
mean y of east–west nodes — the plain node centroid is biased ≈ 4 m), only
junctions with ≥ 3 arms (Town01: 12 T-junctions; bends/straights excluded),
cached per town. A vehicle approaching a zone (heading ray enters it within
`yield_lookahead_m` = 20 m) yields — zone edge as a virtual stop — to **crossing**
traffic (heading difference 45°–135°; incl. the ego) that is inside the zone
(unless already leaving it) or that will reach the zone earlier
(`distance_to_edge / v`, deterministic tie-break). Vehicles inside a zone never
yield (no deadlock inside), and after `yield_max_wait_s` = 6 s at the edge a
vehicle only yields to traffic already inside. Simplifications (documented, not
modelled): turns across oncoming traffic, lane-level conflict matrices.

### Diagnostics

`actor.last_traffic_policy` (also merged into `controller_info`): `constraint`
(`lead`/`signal`/`yield`/None), `lead_gap_m`, `lead_speed_mps`, `lead_ttc_s`,
`signal_state`, `signal_gap_m`, `junction_id`, `yield_gap_m`, `yield_to`,
`accel_ff_mps2`, `settle`. Ego: `info["signals"] = {state, gap_m,
red_light_violations}` and `episode_info["red_light_violations"]` (count of red
stop lines the ego crossed; never enforced).

## NPC route geometry and spawn policy (Stage 7, findings V-01 / V-03)

**Route geometry** (`UnitContract.npc_motion`, `EnvConfig.npc_route_geometry`).
Graph routes sample roads every ~4.3 m, so a 90° junction is a single vertex
with a three-point radius of ~2.5 m — far below the bicycle's minimum turning
radius `L / tan(max_steer)` ≈ 5.0 m. 60 % of NPC routes contained such a
corner; Stanley overshot by up to 7 m and bodies swept through the inner
corner. `fillet_v2` (default) builds the controller path as follows:
straight runs are merged, junction connector chains (2–3 diagonal legs of
2–8 m) are replaced by the corner of the two approach legs, every corner gets
a circular fillet as large as the legs and the drivable mask allow (inner edge
of the body checked; never below the minimum radius), the path is resampled
at 1 m with a proper curvature array, and it is nudged away from off-road
pixels where the lane centreline lies closer than half a body width + 0.3 m
(bounded to 0.6 m). The actor's target speed is capped to
`sqrt(curve_lat_accel_mps2 / |k|)` with a backward deceleration pass, and the
cap's ramp is fed forward to the speed loop (S-01). Routes with a dead-end
turnaround (heading reversal within 12 m) are not given to background actors.
After the nudge, v2 computes chord arc length, tangent heading and signed
three-point circumcircle curvature from the final coordinates. Consecutive
duplicate points are removed; short paths have zero curvature and reversals
use their sampled heading-change rate. Speed caps use this final curvature.
`fillet_v1` preserves the earlier pre-nudge curvature calculation for replay.
The correction does not reject or resample graph routes based on steering
capability and does not reduce obstacle adjustments. A speed cap limits lateral
acceleration; it cannot make an impossible turning radius feasible.

Pedestrians keep their authored geometry. `legacy` reproduces the historical
Savitzky–Golay paths without curvature awareness.

Historical measurements for `fillet_v1` on identical scenes (6 medium scenes × 150 steps): NPC cross-track
error p95 2.1 m → 0.5 m (max 7.6 → 0.8 m); body samples on non-drivable
pixels 4.25 % → 0.6 % of moving NPC-steps, on sidewalks 57 % → 10 % (the
remainder is raster quantisation: lanes are ~1.9 m wide in the 128-px raster
against a 1.8 m body).

**Spawn policy** (`GenerationPolicy`, selected by
`scene_library_generator_version`). `role_traffic_v3` (default): spawn
occupancy (a candidate whose body overlaps or keeps less than 2 m bumper gap
to an already placed body is rejected; lifecycle respawns apply the same
check), unique start nodes per scene, end nodes drawn among nodes reachable
from the start (legacy: ~60 % of attempts had no route), the `rear` pool
measured from the ego start heading in metres (the legacy window was in
pixels and practically empty), `cross_path` candidates starting 8–35 m
upstream of a junction on the ego route and recognised when they turn through
the ego lane (|cos| ≤ 0.7 within 12 m, up to 60 m ahead — Town01 junctions
are T-junctions), `opposite_lane` candidates that start heading against the
ego. `role_traffic_v2` reproduces the pre-Stage-7 generator for existing
libraries and goldens. Measured over 18 scenes: overlapping spawns 24 → 0,
requested density met exactly, realised roles over 12 medium scenes
lead/rear/cross/opposite 19/6/3/5 (was 48/1/4/16 over 28).
`guaranteed_candidate_role="cross_path"` needs a junction on the ego route
(`intersection_required=True`).

## Executable checks

`tests/physics_time/behavior/test_behavior_framework.py` (8) and
`test_traffic_rules.py` (17): spec round-trip, one-transition-per-step, timers
at three `dt`, gap acceptance, IDM fixed points/monotonicity, following without
overlap (both geometry profiles), standstill gap, legacy attribution, free
driving bit-identical, signal cycle = f(t) at two `dt`, stop at red / runner,
proceed on green, yellow rule, decorative lights, junction map geometry,
yield-then-proceed, disabled right-of-way, bounded wait, ego violation count.
