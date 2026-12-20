import numpy as np

from CarlaBEV.envs.geometry import DEFAULT_METRIC_FRAME, MetricFrame
from CarlaBEV.src.control.utils import lateral_error
from CarlaBEV.src.deeprl.reward_signals import carl_ttc_penalty
from CarlaBEV.src.deeprl.reward import REWARD_REFERENCE_DT_S
from CarlaBEV.src.deeprl.comfort import DEFAULT_COMFORT_BOUNDS, count_comfort_violations
from CarlaBEV.semantics import (
    BLOCKING_CLASSES,
    OFFROAD_CLASSES,
    SemanticClass,
    semantic_class_from_rgb,
)


lane_half_width_m = 2.0


def cumulative_lengths(route):
    lengths = [0.0]
    for i in range(1, len(route)):
        dx = route[i][0] - route[i - 1][0]
        dy = route[i][1] - route[i - 1][1]
        lengths.append(lengths[-1] + np.hypot(dx, dy))
    return lengths


def compute_route_progress(px, py, route, route_lengths):
    """
    px, py = ego position
    route = list of points [(x,y), ...]
    route_lengths = cumulative arc-length: [0, d1, d1+d2, ...]
    """

    best_s = 0
    best_dist = 1e9

    for i in range(len(route) - 1):
        A = np.array(route[i])
        B = np.array(route[i + 1])
        P = np.array([px, py])

        # projection
        AB = B - A
        t = np.dot(P - A, AB) / (np.dot(AB, AB) + 1e-9)
        t = np.clip(t, 0, 1)

        closest = A + t * AB
        dist = np.linalg.norm(P - closest)

        if dist < best_dist:
            best_dist = dist
            # arc length s:
            seg_length = np.linalg.norm(AB)
            best_s = route_lengths[i] + t * seg_length

    return best_s


class CaRLRewardFn:
    """
    CaRL reward:

        r_t = RC_t * Π p_t^(i)

    where RC_t is route progress and p_t^(i) are soft penalties.
    Hard penalties (collisions, out-of-bounds) terminate episode
    with -1 reward.

    This version adds *rich debug info* under info["reward"]["debug"].
    """

    def __init__(
        self,
        dt=0.1,
        debug=False,
        debug_every=50,
        lane_center_exponent=1.0,
        lane_center_floor=0.2,
        off_lane_penalty=0.0,
        speed_penalty_scale=6.0,
        speed_penalty_floor=0.1,
        ttc_threshold=4.0,
        ttc_penalty_floor=0.1,
        reward_scale=1.0,
        comfort_penalty_floor=0.2,
        out_of_bounds_m=15.0,
        metric: MetricFrame | None = None,
    ):
        self.metric = metric if metric is not None else DEFAULT_METRIC_FRAME
        self.dt = float(dt)
        # Per-step reward magnitudes are defined at the reference step (0.1 s);
        # finer physics steps receive proportionally smaller per-step rewards so
        # the reward per simulated second is step-invariant (terminal rewards excluded).
        self.step_scale = self.dt / REWARD_REFERENCE_DT_S
        self.debug = debug
        self.debug_every = debug_every
        self._step_count = 0
        self.lane_center_exponent = lane_center_exponent
        self.lane_center_floor = lane_center_floor
        self.off_lane_penalty = off_lane_penalty
        self.speed_penalty_scale = speed_penalty_scale
        self.speed_penalty_floor = speed_penalty_floor
        self.ttc_threshold = ttc_threshold
        self.ttc_penalty_floor = ttc_penalty_floor
        self.reward_scale = reward_scale
        self.comfort_penalty_floor = comfort_penalty_floor

        # Buffers for kinematic derivatives
        self.prev_speed = None
        self.prev_yaw = None
        self.prev_accel_long = None
        self.prev_accel_lat = None
        self.prev_yaw_rate = None
        self.prev_dist2goal = None

        # Hard penalties
        self.terminal_penalty = -1.0
        self.out_of_bounds_threshold_m = float(out_of_bounds_m)

        # Comfort thresholds from CaRL (CARLA table)
        self.comfort_bounds = dict(DEFAULT_COMFORT_BOUNDS)

    # =====================================================
    def reset(self, rx, ry):
        mpp = self.metric.meters_per_pixel
        self._route = [(x * mpp, y * mpp) for x, y in zip(rx, ry)]
        self._route_lengths = cumulative_lengths(self._route)
        self._route_total_m = self._route_lengths[-1]
        #
        self.prev_speed = None
        self.prev_yaw = None
        self.prev_accel_long = None
        self.prev_accel_lat = None
        self.prev_yaw_rate = None
        self.prev_dist2goal = None
        self._step_count = 0
        self._s_prev = None

    @staticmethod
    def _scene_speed_limit_mps(scene_info):
        """Prefer the explicit SI key; fall back to the legacy unit-less value."""
        if "speed_limit_mps" in scene_info:
            return float(scene_info["speed_limit_mps"])
        return CaRLRewardFn._speed_limit_to_mps(scene_info.get("speed_limit", 35.0))

    @staticmethod
    def _speed_limit_to_mps(speed_limit_value):
        # Preserve compatibility with existing configs where the scene speed
        # limit is commonly stored in km/h-like values such as 35.
        speed_limit_value = float(speed_limit_value)
        if speed_limit_value > 20.0:
            return speed_limit_value / 3.6
        return speed_limit_value

    # =========================================================
    def step(self, info):
        self._step_count += 1

        # placeholder structure; will overwrite below
        info["reward"] = {
            "RC_t": 0.0,
            "penalties": {
                "off_lane": 1.0,
                "lane_center": 1.0,
                "speed": 1.0,
                "ttc": 1.0,
                "comfort": 1.0,
            },
            "reward": 0.0,
            "cause": None,
            "debug": {},
        }

        # update comfort-related kinematics
        info = self._update_kinematics(info)

        collision = info["collision"]["collided"]
        tile_class = self._tile_class(info["collision"])
        target_id = info["collision"]["actor_id"]

        # -------------------------
        # 1. Hard terminations
        # -------------------------
        # collision by map (footprint or legacy centre pixel; see Scene._attach_map_contact)
        if self._map_blocking(info["collision"], tile_class):
            info["reward"]["cause"] = "collision"
            info["reward"]["reward"] = self.terminal_penalty
            return self.terminal_penalty, True, "collision", info

        # reaching the goal
        if target_id == "goal":
            info["reward"]["cause"] = "success"
            info["reward"]["reward"] = 1.0
            return 1.0, True, "success", info

        # checkpoint / intermediate target
        if collision == "target" and target_id is not None:
            info["reward"]["cause"] = "ckpt"
            info["reward"]["reward"] = 0.1
            return 0.1, False, "ckpt", info

        # dynamic actor collision
        if collision is not None and collision in ["vehicle", "pedestrian"]:
            info["reward"]["cause"] = "collision"
            info["reward"]["reward"] = self.terminal_penalty
            return self.terminal_penalty, True, "collision", info

        # out of bounds
        if info["hero"]["dist2wp_m"] > self.out_of_bounds_threshold_m:
            info["reward"]["cause"] = "out_of_bounds"
            info["reward"]["reward"] = self.terminal_penalty
            return self.terminal_penalty, True, "out_of_bounds", info

        # -------------------------
        # 2. Route completion RC_t
        # -------------------------
        x, y, yaw, speed_mps = info["hero"]["state_m"]

        # Compute arc-length progress along route (in meters)
        s_t = compute_route_progress(x, y, self._route, self._route_lengths)

        # Initialize buffer on first step
        if not hasattr(self, "_s_prev") or self._s_prev is None:
            self._s_prev = s_t

        RC_raw_m = max(0.0, s_t - self._s_prev)

        # Update previous for next time step
        self._s_prev = s_t

        # Convert to normalized RC_t in [0,1]
        route_total_m = self._route_lengths[-1]
        if route_total_m > 0:
            RC_t = RC_raw_m / route_total_m
        else:
            RC_t = 0.0

        # Progress per *reference* step (0.1 s) so the saturation point does not
        # move with the physics step; the final reward is rescaled to ``dt``.
        RC_t = float(np.clip(RC_t * 100 / self.step_scale, 0.0, 1.0))
        # -------------------------
        # 3. Soft penalty factors
        # -------------------------
        p_factors = {}

        # 3.1 distance to route center (use full route polyline so segment behind
        # target_idx is never dropped between sparse waypoints).
        route_wps = getattr(self, "_route", None)
        if route_wps is not None and len(route_wps) >= 2:
            wps = np.asarray(route_wps, dtype=float)
        else:
            xs, ys, _ = info["hero"]["next_wps_m"]
            wps = np.array([xs, ys]).T
        dist2route = lateral_error(x, y, wps, signed=True)
        dist_m = abs(dist2route)

        if dist_m <= 0.0:
            p_route = 1.0
        else:
            p_route = max(
                self.lane_center_floor,
                1.0 - (dist_m / lane_half_width_m) ** self.lane_center_exponent,
            )
        p_factors["lane_center"] = float(p_route)

        # 3.2 off-lane
        far_from_route = dist_m > (1.5 * lane_half_width_m)
        off_lane = self._map_offroad(info["collision"], tile_class) or far_from_route
        p_factors["off_lane"] = self.off_lane_penalty if off_lane else 1.0

        # 3.3 speeding
        speed_limit_mps = self._scene_speed_limit_mps(info["scene"])
        overspeed_mps = max(speed_mps - speed_limit_mps, 0.0)

        if overspeed_mps <= 0.0:
            p_speed = 1.0
        else:
            # Monotone overspeed penalty with a floor to keep reward gradients alive.
            p_speed = max(
                self.speed_penalty_floor,
                float(np.exp(-overspeed_mps / self.speed_penalty_scale)),
            )

        p_factors["speed"] = p_speed

        # 3.4 TTC
        hero_state = info["hero"]["state_m"]
        actors_state = info["collision"]["actors_state"]
        p_ttc, ttc = carl_ttc_penalty(
            hero_state, actors_state, threshold=self.ttc_threshold
        )
        p_ttc = max(self.ttc_penalty_floor, float(p_ttc))
        p_factors["ttc"] = float(p_ttc)

        # 3.5 Comfort
        comfort_violations, comfort_metrics = self._count_comfort_violations(
            info, return_metrics=True
        )
        if comfort_violations > 0:
            p_comfort = 1.0 - 0.5 * (comfort_violations / 6.0)
        else:
            p_comfort = 1.0
        p_factors["comfort"] = float(p_comfort)

        # -------------------------
        # 4. Multiply penalties
        # -------------------------
        P_t = 1.0
        for name, p in p_factors.items():
            P_t *= p

        # -------------------------
        # 5. Final reward
        # -------------------------
        reward = RC_t * P_t
        reward = float(np.clip(reward, 0.0, 1.0)) * self.step_scale

        # For CaRL: normal transitions have no explicit "cause"
        terminated = False
        cause = None

        # -------------------------
        # 6. Attach debug info
        # -------------------------
        info["reward"]["RC_t"] = RC_t
        info["reward"]["penalties"] = p_factors
        info["reward"]["reward"] = reward
        info["reward"]["cause"] = cause

        info["reward"]["debug"] = {
            "x": float(x),
            "y": float(y),
            "speed": float(speed_mps),
            "speed_limit": float(speed_limit_mps),
            "overspeed": float(overspeed_mps),
            "dist2route": float(dist2route),
            "lat_err_clipped": float(dist_m),
            "ttc": float(ttc if ttc is not None else -1.0),
            "P_t": float(P_t),
            "comfort_violations": int(comfort_violations),
            "comfort_metrics": comfort_metrics,
        }
        #        print(p_factors)

        # Optional console logging
        if False:
            print(
                f"[CaRL] step={self._step_count} RC_t={RC_t:.4f} "
                f"reward={reward:.4f} P_t={P_t:.4f} "
                f"off_lane={p_factors['off_lane']:.2f} "
                f"lane_center={p_factors['lane_center']:.2f} "
                f"speed={p_factors['speed']:.2f} "
                f"ttc={p_factors['ttc']:.2f} "
                f"comfort={p_factors['comfort']:.2f} "
                f"dist2route={dist2route:.3f} overspeed={overspeed_mps:.3f} ttc={ttc}"
            )

        return reward, terminated, cause, info

    # -----------------------------------------------------
    # tile check: off-lane/sidewalk
    # -----------------------------------------------------
    @staticmethod
    def _tile_class(collision_info):
        tile_class = collision_info.get("tile_class")
        if tile_class is not None:
            return SemanticClass(tile_class)
        return semantic_class_from_rgb(collision_info.get("tile"))

    def _is_off_lane(self, tile_class):
        return tile_class in OFFROAD_CLASSES

    def _map_blocking(self, collision_info, tile_class):
        flag = collision_info.get("map_blocking")
        return bool(flag) if flag is not None else tile_class in BLOCKING_CLASSES

    def _map_offroad(self, collision_info, tile_class):
        flag = collision_info.get("map_offroad")
        return bool(flag) if flag is not None else self._is_off_lane(tile_class)

    # -----------------------------------------------------
    # kinematic metrics (for comfort)
    # -----------------------------------------------------
    def _update_kinematics(self, info):
        if all(
            key in info["hero"]
            for key in (
                "accel_long",
                "accel_lat",
                "jerk_long",
                "jerk_lat",
                "yaw_rate",
                "yaw_acc",
            )
        ):
            return info

        x, y, yaw, speed_mps = info["hero"]["state_m"]
        dt = self.dt

        if self.prev_yaw is None:
            yaw_rate = 0.0
        else:
            yaw_rate = (yaw - self.prev_yaw) / dt
        yaw_rate_deg = np.degrees(yaw_rate)

        if self.prev_speed is None:
            accel_long = 0.0
        else:
            accel_long = (speed_mps - self.prev_speed) / dt

        accel_lat = speed_mps * yaw_rate

        if self.prev_accel_long is None:
            jerk_long = 0.0
        else:
            jerk_long = (accel_long - self.prev_accel_long) / dt

        if self.prev_accel_lat is None:
            jerk_lat = 0.0
        else:
            jerk_lat = (accel_lat - self.prev_accel_lat) / dt

        if self.prev_yaw_rate is None:
            yaw_acc_deg = 0.0
        else:
            yaw_acc = (yaw_rate - self.prev_yaw_rate) / dt
            yaw_acc_deg = np.degrees(yaw_acc)

        info["hero"]["accel_long"] = accel_long
        info["hero"]["accel_lat"] = accel_lat
        info["hero"]["jerk_long"] = jerk_long
        info["hero"]["jerk_lat"] = jerk_lat
        info["hero"]["yaw_rate"] = yaw_rate_deg
        info["hero"]["yaw_acc"] = yaw_acc_deg

        self.prev_speed = speed_mps
        self.prev_yaw = yaw
        self.prev_accel_long = accel_long
        self.prev_accel_lat = accel_lat
        self.prev_yaw_rate = yaw_rate

        return info

    # -----------------------------------------------------
    # comfort violation counter (with metrics back)
    # -----------------------------------------------------
    def _count_comfort_violations(self, info, return_metrics=False):
        metrics = info["hero"]
        metrics_out = {
            "accel_long": float(metrics.get("accel_long", 0.0)),
            "accel_lat": float(metrics.get("accel_lat", 0.0)),
            "yaw_rate": float(metrics.get("yaw_rate", 0.0)),
            "jerk_long": float(metrics.get("jerk_long", 0.0)),
            "jerk_lat": float(metrics.get("jerk_lat", 0.0)),
            "yaw_acc": float(metrics.get("yaw_acc", 0.0)),
        }
        violations, _ = count_comfort_violations(metrics_out, self.comfort_bounds)

        if return_metrics:
            return violations, metrics_out
        return violations
