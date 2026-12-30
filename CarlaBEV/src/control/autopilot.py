"""Privileged rule-based driving policy for the ego.

Reads the ego route, actor kinematics, signal states and junction zones. It
never reads scenario behaviour internals (timers, trigger or FSM state).
"""

from __future__ import annotations

import math

import numpy as np

from CarlaBEV.config.action_profiles import get_action_profile_spec
from CarlaBEV.config.autopilot import AutopilotConfig
from CarlaBEV.src.actors.traffic_policy import compute_traffic_command
from CarlaBEV.src.control.route_geometry import curvature_speed_profile
from CarlaBEV.src.geometry.body import Body
from CarlaBEV.src.geometry.collision import gap_between

PATH_SPACING_M = 1.0
CURVATURE_HALF_WINDOW = 3
MIN_CURVE_SPEED_MPS = 0.5  # the ego cannot steer below 0.1 m/s
MIN_PREDICTION_SPEED_MPS = 2.0
STALL_SPEED_MPS = 1.0
TIME_OFFSETS_S = (-0.5, 0.0, 0.5)
SAME_HEADING_TOL_RAD = math.radians(45.0)


def _resample(xs, ys):
    seg = np.hypot(np.diff(xs), np.diff(ys))
    keep = np.concatenate(([True], seg > 1e-6))
    xs, ys = np.asarray(xs)[keep], np.asarray(ys)[keep]
    s = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))))
    grid = np.arange(0.0, s[-1] + 1e-9, PATH_SPACING_M)
    return np.interp(grid, s, xs), np.interp(grid, s, ys), grid


def _heading_and_curvature(x, y):
    if len(x) < 2:
        return np.zeros_like(x), np.zeros_like(x)
    yaw = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    idx = np.arange(len(x))
    hi = np.minimum(idx + CURVATURE_HALF_WINDOW, len(x) - 1)
    lo = np.maximum(idx - CURVATURE_HALF_WINDOW, 0)
    return yaw, (yaw[hi] - yaw[lo]) / ((hi - lo) * PATH_SPACING_M)


def visibility_speed_cap(range_m: float, decel_mps2: float, reaction_s: float) -> float:
    """Largest ``v`` with ``v * reaction + v^2 / (2 decel) <= range``."""
    a, t = float(decel_mps2), float(reaction_s)
    return a * (math.sqrt(t * t + 2.0 * max(range_m, 0.0) / a) - t)


def steering_speed_cap(
    curvature,
    *,
    wheelbase_m: float,
    steer_max_deg: float,
    steer_min_deg: float,
    steer_speed_scale_per_mps: float,
    fraction: float,
):
    """Highest speed at which the ego can steer each curvature.

    The ego's steering limit is ``clamp(steer_max / (1 + k v), steer_min,
    steer_max)``; a curvature ``kappa`` needs ``atan(L kappa)``. The cap is the
    largest ``v`` with ``fraction * limit(v) >= needed``: ``inf`` when even the
    minimum limit suffices, ``0`` when even the maximum does not.
    """
    needed_deg = np.degrees(np.arctan(wheelbase_m * np.abs(np.asarray(curvature))))
    max_deg = fraction * float(steer_max_deg)
    min_deg = fraction * float(steer_min_deg)
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = (max_deg / needed_deg - 1.0) / float(steer_speed_scale_per_mps)
    cap = np.where(needed_deg <= min_deg, np.inf, cap)
    return np.where(needed_deg > max_deg, 0.0, np.maximum(cap, 0.0))


def _brake_into(cap, s, decel_mps2):
    """Lower each cap so the next one can be reached braking at ``decel_mps2``."""
    cap = np.array(cap, dtype=float)
    for i in range(len(cap) - 2, -1, -1):
        ds = max(float(s[i + 1] - s[i]), 0.0)
        cap[i] = min(cap[i], math.sqrt(cap[i + 1] ** 2 + 2.0 * decel_mps2 * ds))
    return cap


class Autopilot:
    def __init__(self, config: AutopilotConfig | None = None):
        self.config = config or AutopilotConfig()
        self.last_debug: dict = {}
        self._path = None
        self._index = 0
        self._waited_s = 0.0

    def reset(self, env) -> None:
        hero = env.map.hero
        x, y, s = _resample(hero.cx_m, hero.cy_m)
        yaw, curvature = _heading_and_curvature(x, y)
        cap = curvature_speed_profile(
            curvature,
            s,
            lat_accel_mps2=self.config.lat_accel_max_mps2,
            decel_mps2=self.config.comfort_decel_mps2,
            v_max_mps=self._speed_limit(env),
        )
        # The lateral-acceleration profile alone can plan a corner faster than
        # the ego's speed-dependent steering limit allows, and the car runs wide.
        steer_cap = steering_speed_cap(
            curvature,
            wheelbase_m=hero.L,
            steer_max_deg=hero.max_action_steer_deg,
            steer_min_deg=hero.min_action_steer_deg,
            steer_speed_scale_per_mps=hero.steer_speed_scale_mps,
            fraction=self.config.steer_authority_fraction,
        )
        cap = np.maximum(np.minimum(cap, steer_cap), MIN_CURVE_SPEED_MPS)
        cap = _brake_into(cap, s, self.config.comfort_decel_mps2)
        self._path = (x, y, yaw, cap)
        self._index = 0
        self._waited_s = 0.0
        self.last_debug = {}

    def act(self, env):
        """Action in ``env.action_space`` for the current state."""
        if self._path is None:
            self.reset(env)
        accel, delta = self._plan(env)
        gsb = self._to_gas_steer_brake(env.map.hero, accel, delta)
        self.last_debug["action_continuous"] = gsb
        spec = get_action_profile_spec(env.cfg.action_profile_id)
        if spec.action_mode == "continuous":
            return np.asarray(gsb, dtype=np.float32)
        return self._nearest_discrete(
            spec.discrete_actions, gsb, env.map.hero, accel_mps2=accel
        )

    def _speed_limit(self, env) -> float:
        return self.config.target_speed_mps or env.units.scene.speed_limit_mps

    def _perception_range(self, env) -> float:
        if self.config.perception_range_m is not None:
            return self.config.perception_range_m
        return 0.5 * env.cfg.size * env.units.metric.meters_per_pixel

    def _visible(self, hero, x_m, y_m, range_m) -> bool:
        dx, dy = x_m - hero.x_m, y_m - hero.y_m
        c, s = math.cos(hero.yaw), math.sin(hero.yaw)
        return abs(dx * c + dy * s) <= range_m and abs(-dx * s + dy * c) <= range_m

    def _advance_index(self, hero) -> int:
        x, y = self._path[0], self._path[1]
        window = slice(self._index, self._index + 20)
        self._index += int(
            np.argmin(np.hypot(x[window] - hero.x_m, y[window] - hero.y_m))
        )
        return self._index

    def _plan(self, env):
        cfg = self.config
        scene = env.map
        hero = scene.hero
        v = float(hero.v_mps)
        range_m = self._perception_range(env)
        index = self._advance_index(hero)

        speed_limit = self._speed_limit(env)
        curve_cap = self._path[3]
        # The speed command is proportional (gain k), so it lags a falling
        # target by slope * (1/k - lookahead). Looking 1/k seconds ahead
        # removes that lag; taking the lowest cap in the window keeps the
        # target from rising into a corner exit before the apex is passed.
        lookahead_s = 1.0 / cfg.speed_gain
        ahead = min(index + int(lookahead_s * v / PATH_SPACING_M), len(curve_cap) - 1)
        caps = {
            "free": speed_limit,
            "curve": float(np.min(curve_cap[index : ahead + 1])),
            "visibility": visibility_speed_cap(
                range_m, hero.max_brake_mps2, cfg.reaction_time_s
            ),
        }
        constraint = min(caps, key=caps.get)
        target = caps[constraint]
        accel = cfg.speed_gain * (target - v)

        actors = [
            actor
            for kind in ("vehicle", "pedestrian")
            for actor in scene.actor_manager.actors.get(kind, [])
            if scene.actor_manager._has_valid_route(actor)
            and self._visible(hero, *actor.body().center(), range_m)
        ]
        signals = [
            light
            for light in scene.actor_manager.actors.get("traffic_light", [])
            if cfg.use_signals
            and self._visible(hero, *light.stop_line_m()[:2], range_m)
        ]
        rules_accel, rules = compute_traffic_command(
            hero,
            [a for a in actors if not self._oncoming_off_path(hero, a, index)],
            target,
            behaviour_accel_mps2=accel,
            signals=signals,
            junctions=scene.junctions,
            rules=env.units.rules,
            waited_s=self._waited_s,
        )
        if rules["constraint"] is not None:
            accel, constraint = rules_accel, rules["constraint"]
            if rules.get("settle"):
                accel = -hero.max_brake_mps2
        yielding = rules["constraint"] == "yield" and v <= 0.5
        self._waited_s = self._waited_s + env.control_dt_s if yielding else 0.0

        conflict_npc_id = None
        conflict = self._path_conflict(hero, actors, index, range_m)
        if conflict is not None:
            distance, actor = conflict
            gap = distance - cfg.conflict_stop_buffer_m
            cap = math.sqrt(2.0 * cfg.comfort_decel_mps2 * max(gap, 0.0))
            required = v * v / (2.0 * max(gap, 0.1))
            conflict_accel = cfg.speed_gain * (cap - v)
            emergency = v > 0.0 and (
                required > cfg.comfort_decel_mps2
                or (
                    distance / max(v, 0.1) < cfg.emergency_ttc_s
                    and required > 0.5 * cfg.comfort_decel_mps2
                )
            )
            if emergency or gap <= 0.0:
                conflict_accel = -hero.max_brake_mps2
            if emergency or conflict_accel < accel:
                accel, target = min(accel, conflict_accel), min(target, cap)
                conflict_npc_id = getattr(actor, "npc_id", None)
                constraint = (
                    "emergency"
                    if emergency
                    else "pedestrian"
                    if actor.body().is_circle
                    else "conflict"
                )

        delta, _ = hero.stanley_control()
        self.last_debug = {
            "constraint": constraint,
            "target_speed_mps": float(target),
            "accel_mps2": float(accel),
            "delta_rad": float(delta),
            "conflict_npc_id": (
                None if conflict_npc_id is None else str(conflict_npc_id)
            ),
        }
        return float(accel), float(delta)

    def _oncoming_off_path(self, hero, actor, index) -> bool:
        """Opposite-lane traffic, which the straight lead corridor would pick up."""
        body = actor.body()
        turn = (body.yaw - hero.yaw + math.pi) % (2.0 * math.pi) - math.pi
        if abs(turn) <= math.pi - SAME_HEADING_TOL_RAD:
            return False
        x, y = self._path[0][index:], self._path[1][index:]
        cx, cy = body.center()
        clearance = 0.5 * (hero.width_m + body.footprint.width_m)
        return float(np.min(np.hypot(x - cx, y - cy))) > clearance

    def _path_conflict(self, hero, actors, index, range_m):
        """``(distance along the route, actor)`` of the first predicted contact."""
        if not actors:
            return None
        cfg = self.config
        x, y, yaw, _ = self._path
        speed = max(float(hero.v_mps), MIN_PREDICTION_SPEED_MPS)
        reach = min(range_m, speed * cfg.conflict_horizon_s)
        moving = []
        for actor in actors:
            body = actor.body()
            cx, cy = body.center()
            forward = (cx - hero.x_m) * math.cos(hero.yaw) + (cy - hero.y_m) * math.sin(
                hero.yaw
            )
            turn = (body.yaw - hero.yaw + math.pi) % (2.0 * math.pi) - math.pi
            if forward < 0.0 and abs(turn) < SAME_HEADING_TOL_RAD:
                continue
            radius = body.footprint.radius_m + abs(body.footprint.center_offset_m)
            moving.append((actor, body, body.velocity(), radius))

        ego_reach = hero.footprint.radius_m + abs(hero.footprint.center_offset_m)
        steps = min(int(reach / PATH_SPACING_M), len(x) - 1 - index)
        for step in range(steps + 1):
            i = index + step
            distance = step * PATH_SPACING_M
            t = distance / speed
            ego = None
            for actor, body, (vx, vy), radius in moving:
                for offset in TIME_OFFSETS_S:
                    at = max(t + offset, 0.0)
                    px, py = body.x_m + vx * at, body.y_m + vy * at
                    limit = ego_reach + radius + cfg.conflict_margin_m
                    if math.hypot(px - x[i], py - y[i]) > limit:
                        continue
                    if ego is None:
                        ego = Body(hero.footprint, x[i], y[i], yaw[i])
                    other = Body(body.footprint, px, py, body.yaw)
                    if gap_between(ego, other) <= cfg.conflict_margin_m:
                        return distance, actor
        return None

    @staticmethod
    def _to_gas_steer_brake(hero, accel, delta):
        """Inverse of the ego's steering, throttle and brake model (lags ignored)."""
        total = accel + hero.longitudinal_resistance_accel()
        gas = min(max(total / hero.max_accel_mps2, 0.0), 1.0)
        brake = min(max(-total / hero.max_brake_mps2, 0.0), 1.0)
        full_lock = hero.steering(1.0)
        steer = 0.0 if full_lock <= 0.0 else min(max(delta / full_lock, -1.0), 1.0)
        return [float(gas), float(steer), float(brake)]

    def _nearest_discrete(self, actions, gsb, hero, accel_mps2=None) -> int:
        """Brake wins when coasting is not enough; otherwise steer, then gas."""
        gas, steer, brake = gsb
        wants_brake = brake * hero.max_brake_mps2 > 0.5 * self.config.comfort_decel_mps2
        candidates = [
            i for i, (_, _, b) in enumerate(actions) if (b > 0.0) == wants_brake
        ]
        wants_speed = gas > 0.0 if accel_mps2 is None else accel_mps2 > 0.0
        if not wants_brake and wants_speed and hero.v_mps < STALL_SPEED_MPS:
            # Steering alone must not pick a zero-throttle action and stall the
            # ego: a small wanted throttle (a slow corner target from rest)
            # would otherwise round to none and the ego would never move.
            candidates = [i for i in candidates if actions[i][0] > 0.0]
        return min(
            candidates,
            key=lambda i: (
                2.0 * abs(actions[i][1] - steer) + abs(actions[i][0] - gas),
                i,
            ),
        )
