from __future__ import annotations

from collections import deque
import json
import math
import os

import numpy as np

from CarlaBEV.contracts.info import METRICS_SCHEMA_VERSION
from CarlaBEV.semantics import OFFROAD_CLASSES
from CarlaBEV.src.deeprl.comfort import DEFAULT_COMFORT_BOUNDS, count_comfort_violations
from CarlaBEV.src.deeprl.route_progress import RoutePolyline


COMFORT_KEYS = (
    "accel_long",
    "accel_lat",
    "jerk_long",
    "jerk_lat",
    "yaw_rate",
    "yaw_acc",
)
_DEG_TO_RAD = math.pi / 180.0


def _threshold_key(value: float) -> str:
    return str(float(value))


def _resolve_min_ttc_npc_id(collision: dict, ttc_val: float) -> str | None:
    npc_id = collision.get("min_ttc_npc_id")
    if npc_id is not None:
        return str(npc_id)
    actors_state = collision.get("actors_state")
    if isinstance(actors_state, list):
        best_ttc = math.inf
        best_npc = None
        for entry in actors_state:
            if not isinstance(entry, dict):
                continue
            entry_ttc = entry.get("ttc_s")
            if entry_ttc is None or not math.isfinite(entry_ttc):
                continue
            entry_ttc = float(entry_ttc)
            if entry_ttc < best_ttc:
                best_ttc = entry_ttc
                best_npc = entry.get("npc_id")
        if best_npc is not None and math.isclose(
            best_ttc, ttc_val, rel_tol=1e-9, abs_tol=1e-9
        ):
            return str(best_npc)
    if ttc_val == 0.0 and collision.get("npc_id") is not None:
        return str(collision["npc_id"])
    return None


def _is_offroad(collision: dict) -> bool:
    flag = collision.get("map_offroad")
    if flag is not None:
        return bool(flag)
    tile_class = collision.get("tile_class")
    return tile_class is not None and int(tile_class) in {
        int(c) for c in OFFROAD_CLASSES
    }


class EpisodeStats:
    def __init__(
        self,
        *,
        route_polyline: RoutePolyline | None = None,
        initial_pos_m: tuple[float, float] | None = None,
        physics_dt_s: float = 0.1,
        offroad_terminate_after_s: float = 4.0,
        route_deviation_threshold_m: float = 15.0,
        ttc_thresholds_s: tuple[float, ...] = (1.0, 2.0),
        metrics_trace: bool = False,
    ):
        self.rewards = []
        self.speeds = []
        self.progress = []
        self.ttc = []
        self.cause = None
        self.comfort_values = {key: [] for key in COMFORT_KEYS}
        self.comfort_step_violations = []
        self.harsh_brake_flags = []
        # NPC body contact with the static map (moving NPC-steps).
        self.npc_moving_steps = 0
        self.npc_blocking_contact_steps = 0
        self.npc_offroad_contact_steps = 0

        # --- Reward-independent structured metrics (ENV-01) ---
        self._route_polyline = route_polyline
        self._route_length_m = (
            float(route_polyline.total_length_m) if route_polyline is not None else 0.0
        )
        self._physics_dt_s = float(physics_dt_s)
        self._offroad_terminate_after_s = float(offroad_terminate_after_s)
        self._route_deviation_threshold_m = float(route_deviation_threshold_m)
        self._ttc_thresholds: tuple[tuple[str, float], ...] = tuple(
            (_threshold_key(t), float(t)) for t in ttc_thresholds_s
        )
        self._metrics_trace = bool(metrics_trace)

        self._prev_pos_m: tuple[float, float] | None = (
            (float(initial_pos_m[0]), float(initial_pos_m[1]))
            if initial_pos_m is not None
            else None
        )
        self._distance_driven_m: float = 0.0
        self._distance_offroad_m: float = 0.0
        self._max_route_progress_m: float = 0.0
        self._last_offroad: bool = False
        self._last_min_ttc_s: float | None = None
        self._last_sim_time_s: float = 0.0
        self._substep_count: int = 0

        # TTC episode extrema & exposure durations
        self._min_ttc_s: float | None = None
        self._min_ttc_t_s: float | None = None
        self._min_ttc_npc_id: str | None = None
        self._time_below_ttc_s: dict[str, float] = {
            key: 0.0 for key, _ in self._ttc_thresholds
        }

        # SI comfort extrema
        self._comfort_seen: bool = False
        self._lon_accel_min: float = 0.0
        self._lon_accel_max: float = 0.0
        self._abs_lat_accel_max: float = 0.0
        self._abs_yaw_rate_max: float = 0.0
        self._abs_yaw_accel_max: float = 0.0
        self._abs_lon_jerk_max: float = 0.0
        self._abs_jerk_mag_max: float = 0.0

        # Opt-in kinematic trace
        self._trace: dict[str, list[float]] | None = (
            {
                "t_s": [],
                "speed_mps": [],
                "lon_accel_mps2": [],
                "lat_accel_mps2": [],
                "yaw_rad": [],
                "yaw_rate_rad_s": [],
            }
            if self._metrics_trace
            else None
        )

        # Reward-independent infraction events & rising-edge state
        self._infractions: list[dict] = []
        self._active_actor_collision: tuple[str, str | None] | None = None
        self._active_layout_collision: bool = False
        self._prev_red_light_violations: int = 0
        self._active_route_deviation: bool = False
        self._consecutive_offroad_steps: int = 0
        self._offroad_infraction_emitted: bool = False

    @staticmethod
    def _progress_from_scene(info):
        scene = info.get("scene", {})
        route_length_m = float(scene.get("route_length", 0.0) or 0.0)
        dist2goal_m = float(scene.get("dist2goal_m", 0.0) or 0.0)
        if route_length_m <= 1e-6:
            return None
        return float(np.clip(1.0 - (dist2goal_m / route_length_m), 0.0, 1.0))

    def step(self, info, *, route_progress_m: float | None = None):
        reward_info = info.get("reward", {})
        r = reward_info.get("reward", 0.0)
        self.rewards.append(r)

        c = reward_info.get("cause")
        if c is not None:
            self.cause = c

        hero = info.get("hero", {})
        scene = info.get("scene", {})
        collision = info.get("collision", {})
        signals = info.get("signals", {})

        state_m = hero.get("state_m")
        if state_m is not None and len(state_m) >= 4:
            x_m = float(state_m[0])
            y_m = float(state_m[1])
            yaw_rad = float(state_m[2])
            v = float(hero.get("speed_mps", state_m[3]))
        else:
            x_m = 0.0
            y_m = 0.0
            yaw_rad = 0.0
            v = float(hero.get("speed_mps", 0.0))
        self.speeds.append(v)

        # Legacy progress (kept for backward compatibility)
        if "progress" in reward_info:
            self.progress.append(reward_info["progress"])
        else:
            derived_progress = self._progress_from_scene(info)
            if derived_progress is not None:
                self.progress.append(derived_progress)

        # Legacy comfort averages & NPC map contact
        comfort_metrics = {key: float(hero.get(key, 0.0)) for key in COMFORT_KEYS}
        for key, value in comfort_metrics.items():
            self.comfort_values[key].append(abs(value))

        npc_contact = scene.get("npc_map_contact")
        if npc_contact:
            self.npc_moving_steps += int(npc_contact.get("moving", 0))
            self.npc_blocking_contact_steps += int(npc_contact.get("blocking", 0))
            self.npc_offroad_contact_steps += int(npc_contact.get("offroad", 0))

        violations, _ = count_comfort_violations(
            comfort_metrics, DEFAULT_COMFORT_BOUNDS
        )
        self.comfort_step_violations.append(1.0 if violations > 0 else 0.0)
        self.harsh_brake_flags.append(
            1.0
            if comfort_metrics["accel_long"] < -DEFAULT_COMFORT_BOUNDS["accel_long"]
            else 0.0
        )

        # --- Reward-independent structured metrics accumulation ---
        self._substep_count += 1
        dt_s = float(
            hero.get("physics_dt_s", scene.get("physics_dt_s", self._physics_dt_s))
        )
        step_idx = int(
            hero.get("step_index", scene.get("step_index", self._substep_count))
        )
        if "sim_time_s" in hero:
            t_s = float(hero["sim_time_s"])
        elif "sim_time_s" in scene:
            t_s = float(scene["sim_time_s"])
        else:
            t_s = step_idx * dt_s
        self._last_sim_time_s = t_s

        # 1. Odometer & off-road odometer
        if self._prev_pos_m is None:
            last_state_m = hero.get("last_state_m")
            if last_state_m is not None and len(last_state_m) >= 2:
                self._prev_pos_m = (float(last_state_m[0]), float(last_state_m[1]))
            else:
                self._prev_pos_m = (x_m, y_m)
        step_dist = math.hypot(x_m - self._prev_pos_m[0], y_m - self._prev_pos_m[1])
        self._prev_pos_m = (x_m, y_m)
        self._distance_driven_m += step_dist

        offroad = _is_offroad(collision)
        self._last_offroad = offroad
        if offroad:
            self._distance_offroad_m += step_dist

        # 2. Arc-length route progress (monotone max)
        if route_progress_m is not None:
            s_t = float(route_progress_m)
        elif self._route_polyline is not None and self._route_length_m > 0.0:
            s_t = self._route_polyline.project(x_m, y_m)
        else:
            s_t = 0.0
        if s_t > self._max_route_progress_m:
            self._max_route_progress_m = (
                min(s_t, self._route_length_m) if self._route_length_m > 0.0 else s_t
            )

        # 3. TTC (finite samples only from info["collision"]["min_ttc_s"])
        raw_ttc = collision.get("min_ttc_s")
        if raw_ttc is not None and math.isfinite(raw_ttc):
            ttc_val = max(0.0, float(raw_ttc))
            self._last_min_ttc_s = ttc_val
            self.ttc.append(ttc_val)
            if self._min_ttc_s is None or ttc_val < self._min_ttc_s:
                self._min_ttc_s = ttc_val
                self._min_ttc_t_s = t_s
                self._min_ttc_npc_id = _resolve_min_ttc_npc_id(collision, ttc_val)
            for key, threshold in self._ttc_thresholds:
                if ttc_val < threshold:
                    self._time_below_ttc_s[key] += dt_s
        else:
            self._last_min_ttc_s = None

        # 4. SI comfort extrema & optional trace
        lon_accel = comfort_metrics["accel_long"]
        lat_accel = comfort_metrics["accel_lat"]
        lon_jerk = comfort_metrics["jerk_long"]
        lat_jerk = comfort_metrics["jerk_lat"]
        yaw_rate_rad = comfort_metrics["yaw_rate"] * _DEG_TO_RAD
        yaw_accel_rad = comfort_metrics["yaw_acc"] * _DEG_TO_RAD
        abs_lat = abs(lat_accel)
        abs_yaw_rate = abs(yaw_rate_rad)
        abs_yaw_accel = abs(yaw_accel_rad)
        abs_lon_jerk = abs(lon_jerk)
        abs_jerk_mag = math.hypot(lon_jerk, lat_jerk)

        if not self._comfort_seen:
            self._comfort_seen = True
            self._lon_accel_min = lon_accel
            self._lon_accel_max = lon_accel
            self._abs_lat_accel_max = abs_lat
            self._abs_yaw_rate_max = abs_yaw_rate
            self._abs_yaw_accel_max = abs_yaw_accel
            self._abs_lon_jerk_max = abs_lon_jerk
            self._abs_jerk_mag_max = abs_jerk_mag
        else:
            if lon_accel < self._lon_accel_min:
                self._lon_accel_min = lon_accel
            if lon_accel > self._lon_accel_max:
                self._lon_accel_max = lon_accel
            if abs_lat > self._abs_lat_accel_max:
                self._abs_lat_accel_max = abs_lat
            if abs_yaw_rate > self._abs_yaw_rate_max:
                self._abs_yaw_rate_max = abs_yaw_rate
            if abs_yaw_accel > self._abs_yaw_accel_max:
                self._abs_yaw_accel_max = abs_yaw_accel
            if abs_lon_jerk > self._abs_lon_jerk_max:
                self._abs_lon_jerk_max = abs_lon_jerk
            if abs_jerk_mag > self._abs_jerk_mag_max:
                self._abs_jerk_mag_max = abs_jerk_mag

        if self._trace is not None:
            self._trace["t_s"].append(t_s)
            self._trace["speed_mps"].append(v)
            self._trace["lon_accel_mps2"].append(lon_accel)
            self._trace["lat_accel_mps2"].append(lat_accel)
            self._trace["yaw_rad"].append(yaw_rad)
            self._trace["yaw_rate_rad_s"].append(yaw_rate_rad)

        # 5. Reward-independent infraction events
        self._record_infractions(
            collision=collision,
            signals=signals,
            hero=hero,
            offroad=offroad,
            t_s=t_s,
            step_idx=step_idx,
            dt_s=dt_s,
            speed_mps=v,
            x_m=x_m,
            y_m=y_m,
        )

    def _append_infraction(
        self,
        infraction_type: str,
        *,
        t_s: float,
        step_idx: int,
        speed_mps: float,
        x_m: float,
        y_m: float,
        npc_id: str | None = None,
        classification: str | None = None,
    ) -> None:
        event: dict = {
            "type": infraction_type,
            "t_s": float(t_s),
            "step": int(step_idx),
            "ego_speed_mps": float(speed_mps),
            "ego_pos_m": [float(x_m), float(y_m)],
        }
        if npc_id is not None:
            event["npc_id"] = str(npc_id)
        if classification is not None:
            event["classification"] = str(classification)
        self._infractions.append(event)

    def _record_infractions(
        self,
        *,
        collision: dict,
        signals: dict,
        hero: dict,
        offroad: bool,
        t_s: float,
        step_idx: int,
        dt_s: float,
        speed_mps: float,
        x_m: float,
        y_m: float,
    ) -> None:
        # Dynamic actor collision
        collided = collision.get("collided")
        if collided in ("pedestrian", "vehicle"):
            npc_id = collision.get("npc_id")
            npc_key = str(npc_id) if npc_id is not None else None
            token = (str(collided), npc_key)
            if self._active_actor_collision != token:
                self._active_actor_collision = token
                self._append_infraction(
                    f"collision_{collided}",
                    t_s=t_s,
                    step_idx=step_idx,
                    speed_mps=speed_mps,
                    x_m=x_m,
                    y_m=y_m,
                    npc_id=npc_key,
                    classification=collision.get("classification"),
                )
        else:
            self._active_actor_collision = None

        # Static / layout collision
        map_blocking = bool(collision.get("map_blocking", False))
        if map_blocking:
            if not self._active_layout_collision:
                self._active_layout_collision = True
                self._append_infraction(
                    "collision_layout",
                    t_s=t_s,
                    step_idx=step_idx,
                    speed_mps=speed_mps,
                    x_m=x_m,
                    y_m=y_m,
                )
        else:
            self._active_layout_collision = False

        # Red-light crossing
        rl_count = int(signals.get("red_light_violations", 0) or 0)
        if rl_count > self._prev_red_light_violations:
            for _ in range(rl_count - self._prev_red_light_violations):
                self._append_infraction(
                    "red_light",
                    t_s=t_s,
                    step_idx=step_idx,
                    speed_mps=speed_mps,
                    x_m=x_m,
                    y_m=y_m,
                )
            self._prev_red_light_violations = rl_count

        # Route deviation
        dist2wp_m = hero.get("dist2wp_m")
        deviated = (
            dist2wp_m is not None
            and float(dist2wp_m) > self._route_deviation_threshold_m
        )
        if deviated:
            if not self._active_route_deviation:
                self._active_route_deviation = True
                self._append_infraction(
                    "route_deviation",
                    t_s=t_s,
                    step_idx=step_idx,
                    speed_mps=speed_mps,
                    x_m=x_m,
                    y_m=y_m,
                )
        else:
            self._active_route_deviation = False

        # Sustained off-road (reward-independent)
        if offroad:
            self._consecutive_offroad_steps += 1
            if (
                not self._offroad_infraction_emitted
                and self._offroad_terminate_after_s > 0.0
                and (self._consecutive_offroad_steps * dt_s)
                >= (self._offroad_terminate_after_s - 1e-9)
            ):
                self._offroad_infraction_emitted = True
                self._append_infraction(
                    "offroad_termination",
                    t_s=t_s,
                    step_idx=step_idx,
                    speed_mps=speed_mps,
                    x_m=x_m,
                    y_m=y_m,
                )
        else:
            self._consecutive_offroad_steps = 0
            self._offroad_infraction_emitted = False

    def step_metrics(self) -> dict:
        """Cheap per-step scalar metrics (final physics substep)."""
        out: dict = {
            "route_progress_m": float(self._max_route_progress_m),
            "distance_driven_m": float(self._distance_driven_m),
            "offroad": bool(self._last_offroad),
        }
        if self._last_min_ttc_s is not None:
            out["min_ttc_s"] = float(self._last_min_ttc_s)
        return out

    def build_episode_metrics(
        self,
        *,
        termination: str | None = None,
        truncated: bool | None = None,
        duration_s: float | None = None,
    ) -> dict:
        """Assemble the versioned ``episode_info['metrics']`` dictionary."""
        term = str(
            termination if termination is not None else (self.cause or "unknown")
        )
        trunc = bool(truncated if truncated is not None else (term == "max_actions"))
        dur = float(duration_s if duration_s is not None else self._last_sim_time_s)

        route_length_m = float(self._route_length_m)
        if term == "success" and route_length_m > 0.0:
            route_progress_m = route_length_m
            route_completion = 1.0
        elif route_length_m > 0.0:
            route_progress_m = float(
                min(max(0.0, self._max_route_progress_m), route_length_m)
            )
            route_completion = float(
                min(1.0, max(0.0, route_progress_m / route_length_m))
            )
        else:
            route_progress_m = float(max(0.0, self._max_route_progress_m))
            route_completion = 1.0 if term == "success" else 0.0

        ttc_dict: dict = {
            "time_below_ttc_s": {
                key: float(val) for key, val in self._time_below_ttc_s.items()
            },
        }
        if self._min_ttc_s is not None:
            ttc_dict["min_ttc_s"] = float(self._min_ttc_s)
            ttc_dict["min_ttc_t_s"] = float(self._min_ttc_t_s)
            if self._min_ttc_npc_id is not None:
                ttc_dict["min_ttc_npc_id"] = str(self._min_ttc_npc_id)

        metrics: dict = {
            "metrics_schema_version": METRICS_SCHEMA_VERSION,
            "outcome": {
                "termination": term,
                "truncated": trunc,
                "duration_s": dur,
            },
            "progress": {
                "route_length_m": route_length_m,
                "route_progress_m": route_progress_m,
                "route_completion": route_completion,
                "distance_driven_m": float(self._distance_driven_m),
                "distance_offroad_m": float(self._distance_offroad_m),
            },
            "infractions": [dict(ev) for ev in self._infractions],
            "ttc": ttc_dict,
            "comfort": {
                "lon_accel_min": float(self._lon_accel_min),
                "lon_accel_max": float(self._lon_accel_max),
                "abs_lat_accel_max": float(self._abs_lat_accel_max),
                "abs_yaw_rate_max": float(self._abs_yaw_rate_max),
                "abs_yaw_accel_max": float(self._abs_yaw_accel_max),
                "abs_lon_jerk_max": float(self._abs_lon_jerk_max),
                "abs_jerk_mag_max": float(self._abs_jerk_mag_max),
            },
        }
        if self._trace is not None:
            metrics["trace"] = {key: list(vals) for key, vals in self._trace.items()}
        return metrics

    @property
    def episode_return(self):
        return float(np.sum(self.rewards))

    @property
    def mean_speed(self):
        return float(np.mean(self.speeds)) if self.speeds else 0.0

    @property
    def mean_ttc(self) -> float | None:
        """Deprecated: arithmetic mean over finite TTC samples (None when no finite sample)."""
        return float(np.mean(self.ttc)) if self.ttc else None

    @property
    def mean_progress(self):
        return float(np.mean(self.progress)) if self.progress else 0.0

    @property
    def final_progress(self):
        return float(self.progress[-1]) if self.progress else 0.0

    def mean_abs_metric(self, key):
        values = self.comfort_values.get(key, [])
        return float(np.mean(values)) if values else 0.0

    @property
    def comfort_violation_rate(self):
        return (
            float(np.mean(self.comfort_step_violations))
            if self.comfort_step_violations
            else 0.0
        )

    @property
    def harsh_brake_rate(self):
        return float(np.mean(self.harsh_brake_flags)) if self.harsh_brake_flags else 0.0

    @property
    def npc_nondrivable_contact_fraction(self):
        return (
            self.npc_blocking_contact_steps / self.npc_moving_steps
            if self.npc_moving_steps
            else 0.0
        )

    @property
    def npc_sidewalk_contact_fraction(self):
        return (
            self.npc_offroad_contact_steps / self.npc_moving_steps
            if self.npc_moving_steps
            else 0.0
        )


class Stats:
    def __init__(
        self,
        maxlen=200,
        *,
        physics_dt_s: float = 0.1,
        offroad_terminate_after_s: float = 4.0,
        route_deviation_threshold_m: float = 15.0,
        ttc_thresholds_s: tuple[float, ...] = (1.0, 2.0),
        metrics_trace: bool = False,
    ):
        self._physics_dt_s = float(physics_dt_s)
        self._offroad_terminate_after_s = float(offroad_terminate_after_s)
        self._route_deviation_threshold_m = float(route_deviation_threshold_m)
        self._ttc_thresholds_s = tuple(float(t) for t in ttc_thresholds_s)
        self._metrics_trace = bool(metrics_trace)
        self.current = self._new_episode()
        self.history = deque(maxlen=maxlen)
        self.episode = 0

    def _new_episode(
        self,
        *,
        route_polyline: RoutePolyline | None = None,
        initial_pos_m: tuple[float, float] | None = None,
    ) -> EpisodeStats:
        return EpisodeStats(
            route_polyline=route_polyline,
            initial_pos_m=initial_pos_m,
            physics_dt_s=self._physics_dt_s,
            offroad_terminate_after_s=self._offroad_terminate_after_s,
            route_deviation_threshold_m=self._route_deviation_threshold_m,
            ttc_thresholds_s=self._ttc_thresholds_s,
            metrics_trace=self._metrics_trace,
        )

    def reset(
        self,
        *,
        route_polyline: RoutePolyline | None = None,
        initial_pos_m: tuple[float, float] | None = None,
    ):
        self.current = self._new_episode(
            route_polyline=route_polyline, initial_pos_m=initial_pos_m
        )

    def step(self, info, *, route_progress_m: float | None = None):
        self.current.step(info, route_progress_m=route_progress_m)

    def terminated(
        self,
        *,
        termination: str | None = None,
        truncated: bool | None = None,
        duration_s: float | None = None,
    ):
        if termination is not None:
            self.current.cause = termination
        # Include the completed episode in rolling statistics before reading them.
        self.history.append(self.current)
        summary = self.get_episode_info(
            termination=termination,
            truncated=truncated,
            duration_s=duration_s,
        )
        self.episode += 1
        self.reset()
        return summary

    def _count(self, name):
        vals = [ep.cause for ep in self.history]
        return vals.count(name) / len(vals) if vals else 0.0

    @property
    def success_rate(self):
        return self._count("success")

    @property
    def collision_rate(self):
        return self._count("collision")

    @property
    def unfinished_rate(self):
        if not self.history:
            return 0.0
        unfinished = sum(
            1 for ep in self.history if ep.cause not in ("success", "collision")
        )
        return unfinished / len(self.history)

    @property
    def mean_return(self):
        vals = [ep.episode_return for ep in self.history]
        return float(np.mean(vals)) if vals else 0.0

    def get_episode_info(
        self,
        *,
        termination: str | None = None,
        truncated: bool | None = None,
        duration_s: float | None = None,
    ):
        info = {
            "episode": self.episode,
            "termination": (
                termination if termination is not None else self.current.cause
            ),
            "return": self.current.episode_return,
            "length": len(self.current.rewards),
            "mean_reward": self.mean_return,
            "success_rate": self.success_rate,
            "collision_rate": self.collision_rate,
            "unfinished_rate": self.unfinished_rate,
            "mean_speed": self.current.mean_speed,
            "mean_ttc": self.current.mean_ttc,
            "mean_progress": self.current.mean_progress,
            "final_progress": self.current.final_progress,
            "mean_abs_accel_long": self.current.mean_abs_metric("accel_long"),
            "mean_abs_accel_lat": self.current.mean_abs_metric("accel_lat"),
            "mean_abs_jerk_long": self.current.mean_abs_metric("jerk_long"),
            "mean_abs_jerk_lat": self.current.mean_abs_metric("jerk_lat"),
            "mean_abs_yaw_rate": self.current.mean_abs_metric("yaw_rate"),
            "mean_abs_yaw_acc": self.current.mean_abs_metric("yaw_acc"),
            "comfort_violation_rate": self.current.comfort_violation_rate,
            "harsh_brake_rate": self.current.harsh_brake_rate,
            "npc_nondrivable_contact_fraction": self.current.npc_nondrivable_contact_fraction,
            "npc_sidewalk_contact_fraction": self.current.npc_sidewalk_contact_fraction,
            "npc_moving_steps": self.current.npc_moving_steps,
            "metrics": self.current.build_episode_metrics(
                termination=termination,
                truncated=truncated,
                duration_s=duration_s,
            ),
        }
        return info

    def export(self, path="runs/episodes.json"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = [self._serialize(ep, idx) for idx, ep in enumerate(self.history)]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[Stats] Exported {len(data)} episodes to {path}")

    def _serialize(self, ep, idx):
        return {
            "episode": idx,
            "return": ep.episode_return,
            "mean_speed": ep.mean_speed,
            "mean_ttc": ep.mean_ttc,
            "mean_abs_accel_long": ep.mean_abs_metric("accel_long"),
            "mean_abs_accel_lat": ep.mean_abs_metric("accel_lat"),
            "mean_abs_jerk_long": ep.mean_abs_metric("jerk_long"),
            "mean_abs_jerk_lat": ep.mean_abs_metric("jerk_lat"),
            "mean_abs_yaw_rate": ep.mean_abs_metric("yaw_rate"),
            "mean_abs_yaw_acc": ep.mean_abs_metric("yaw_acc"),
            "comfort_violation_rate": ep.comfort_violation_rate,
            "harsh_brake_rate": ep.harsh_brake_rate,
            "cause": ep.cause,
        }
