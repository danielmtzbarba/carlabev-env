import math

import numpy as np

from CarlaBEV.envs.geometry import MetricFrame
from CarlaBEV.src.actors.behavior.framework import (
    AnyOf,
    EgoNearLineM,
    EgoTimeToLineBelowS,
    Trigger,
    trigger_from_spec,
)
from CarlaBEV.src.actors.behavior.jaywalk import (
    CrossBehavior,
    StopMidBehavior,
    StopReturnBehavior,
)
from CarlaBEV.src.actors.pedestrian import Pedestrian
from CarlaBEV.src.actors.vehicle import Vehicle
from CarlaBEV.src.scenes.scenarios import Scenario, validate_trigger_mode
from CarlaBEV.src.scenes.scenarios.corridors import (
    StraightCorridor,
    find_straight_corridors,
    oriented_route_surface,
)
from CarlaBEV.src.scenes.utils import (
    compute_total_dist_m,
    scripted_route_length_m,
)


class JaywalkScenario(Scenario):
    DEFAULT_ANCHOR_X_RAW = 6820.0
    DEFAULT_ANCHOR_Y_RAW_RANGE = (7200, 8000)

    """
    Pedestrian jaywalk scenario with progressive difficulty.

    Samples oriented straight drivable corridors from the town's lane graph
    (or uses an explicit northbound anchor when ``anchor`` / ``anchor_x`` /
    ``anchor_y`` is supplied).

    Levels:
        1: Simple crossing (ped completes)
        2: Stop mid-road
        3: Stop and return
        4: Adds rear vehicle behind ego
    """

    def __init__(
        self, map_size=None, map_name: str = MetricFrame.DEFAULT_MAP_NAME, units=None
    ):
        super().__init__("jaywalk", map_size, units=units)
        self.map_name = str(map_name)

    def _has_explicit_anchor(self, kwargs: dict) -> bool:
        return any(
            kwargs.get(k) is not None for k in ("anchor", "anchor_x", "anchor_y")
        )

    def _select_corridor(
        self, kwargs: dict, np_rng
    ) -> StraightCorridor:
        corridors = find_straight_corridors(self.map_name, min_length_m=95.0)
        if not corridors:
            raise RuntimeError(
                f"No straight corridors found for jaywalk on {self.map_name}."
            )
        corridor_id = kwargs.get("corridor_id")
        if corridor_id is not None:
            for c in corridors:
                if c.corridor_id == str(corridor_id):
                    return c
            raise KeyError(
                f"Unknown corridor_id {corridor_id!r} for jaywalk on {self.map_name}."
            )
        corridor_index = kwargs.get("corridor_index")
        if corridor_index is not None:
            return corridors[int(corridor_index) % len(corridors)]
        return corridors[int(np_rng.integers(0, len(corridors)))]

    def sample(self, level: int = 1, **kwargs):
        """
        Generate randomized scenario depending on complexity level.
        If config_file is passed, it loads explicitly.
        """
        if "config_file" in kwargs and kwargs["config_file"]:
            return super().sample(level=level, **kwargs)
        trigger_mode = validate_trigger_mode(kwargs.get("trigger_mode", "non_reactive"))
        np_rng = kwargs.get("np_rng")
        if np_rng is None:
            np_rng = np.random.default_rng()

        # --- Customization Parameters (Fallback to Random) ---
        ego_speed = kwargs.get("ego_speed", float(np_rng.uniform(8.0, 14.0)))
        corridor_id: str | None = None
        if self._has_explicit_anchor(kwargs):
            raw_lo, raw_hi = self.DEFAULT_ANCHOR_Y_RAW_RANGE
            default_y_raw = 8 * int(np_rng.integers(raw_lo // 8, raw_hi // 8))
            start_x, start_y = self.resolve_anchor(
                kwargs, (self.DEFAULT_ANCHOR_X_RAW, default_y_raw)
            )
            start_y = float(int(round(start_y)))
            heading_rad = -math.pi / 2.0
        else:
            corridor = self._select_corridor(kwargs, np_rng)
            corridor_id = corridor.corridor_id
            heading_rad = corridor.heading_rad
            # Keep 10 m rear buffer for level >= 4 within the verified corridor.
            rear_margin_m = 10.0
            slack_m = max(0.0, min(10.0, corridor.length_m - 75.0 - rear_margin_m))
            s_start_m = rear_margin_m + (
                float(np_rng.uniform(0.0, slack_m)) if slack_m > 0.0 else 0.0
            )
            sx_m = corridor.start_m[0] + s_start_m * math.cos(heading_rad)
            sy_m = corridor.start_m[1] + s_start_m * math.sin(heading_rad)
            start_x, start_y = map(float, self.metric.meters_to_surface((sx_m, sy_m)))

        fx, fy = math.cos(heading_rad), math.sin(heading_rad)
        rx_u, ry_u = -math.sin(heading_rad), math.cos(heading_rad)  # right of travel

        curb_right_m = 3.5
        curb_left_m = 6.5
        cross_offset_m = kwargs.get("cross_offset", float(np_rng.uniform(-3.0, 3.0)))
        cross_delay = kwargs.get("cross_delay", float(np_rng.uniform(1.0, 2.5)))
        pedestrian_speed = kwargs.get(
            "pedestrian_speed", float(np_rng.uniform(1.2, 2.2))
        )
        yield_duration = kwargs.get("yield_duration", float(np_rng.uniform(0.8, 1.6)))
        # Optional gap acceptance: the pedestrian waits at the curb until no
        # vehicle (incl. the ego) would reach it within this TTC. None/0 = jaywalk regardless.
        gap_accept_s = kwargs.get("gap_accept_s", None) or None

        # === Ego vehicle path (75 m straight along corridor) ===
        ego_rx, ego_ry = oriented_route_surface(
            start_x,
            start_y,
            heading_rad,
            length_m=75.0,
            step_m=5.0,
            metric=self.metric,
        )
        len_route = compute_total_dist_m(np.array([ego_rx, ego_ry]), metric=self.metric)

        # === Pedestrian path (cross from right sidewalk to left sidewalk) ===
        s_ped_m = 25.0 + float(np_rng.uniform(-2.0, 2.0))
        s_ped_px = self.m_to_px(s_ped_m)
        ped_center_x = start_x + s_ped_px * fx
        ped_center_y = start_y + s_ped_px * fy
        lat_start_px = self.m_to_px(curb_right_m + cross_offset_m)
        lat_end_px = self.m_to_px(-curb_left_m + cross_offset_m)
        ped_start_x = ped_center_x + lat_start_px * rx_u
        ped_start_y = ped_center_y + lat_start_px * ry_u
        ped_end_x = ped_center_x + lat_end_px * rx_u
        ped_end_y = ped_center_y + lat_end_px * ry_u

        ped_rx = np.linspace(ped_start_x, ped_end_x, 20)
        ped_ry = np.linspace(ped_start_y, ped_end_y, 20)

        # --- Resolve start trigger ---
        start_trigger: Trigger | None = None
        custom_trigger = kwargs.get("start_trigger")
        if custom_trigger is not None:
            start_trigger = (
                custom_trigger
                if isinstance(custom_trigger, Trigger)
                else trigger_from_spec(custom_trigger)
            )
        elif trigger_mode == "reactive":
            # World-fixed crosswalk line spanning the road perpendicular to heading.
            line_min_px = self.m_to_px(min(-curb_left_m, -curb_left_m + cross_offset_m))
            line_max_px = self.m_to_px(max(curb_right_m, curb_right_m + cross_offset_m))
            line_p0_m = self.metric.surface_to_meters(
                (ped_center_x + line_min_px * rx_u, ped_center_y + line_min_px * ry_u)
            )
            line_p1_m = self.metric.surface_to_meters(
                (ped_center_x + line_max_px * rx_u, ped_center_y + line_max_px * ry_u)
            )
            # Match pedestrian curb-to-lane arrival time, capped below initial ego ETA
            # so braking from t=0 prevents premature firing while nominal driving fires.
            lateral_to_lane_m = max(1.0, abs(curb_right_m + cross_offset_m) - 0.9)
            ego_to_line_m = abs(s_ped_m)
            initial_eta_s = ego_to_line_m / max(float(ego_speed), 1.0)
            default_trigger_t = min(
                max(0.8, lateral_to_lane_m / max(float(pedestrian_speed), 0.5)),
                max(0.6, 0.72 * initial_eta_s),
            )
            trigger_time_s = float(kwargs.get("trigger_time_s", default_trigger_t))
            trigger_distance_m = float(
                kwargs.get("trigger_distance_m", min(8.0, 0.5 * ego_to_line_m))
            )
            start_trigger = AnyOf(
                (
                    EgoTimeToLineBelowS(
                        p0_m=(float(line_p0_m[0]), float(line_p0_m[1])),
                        p1_m=(float(line_p1_m[0]), float(line_p1_m[1])),
                        seconds=trigger_time_s,
                        max_distance_m=32.0,
                    ),
                    EgoNearLineM(
                        p0_m=(float(line_p0_m[0]), float(line_p0_m[1])),
                        p1_m=(float(line_p1_m[0]), float(line_p1_m[1])),
                        meters=trigger_distance_m,
                    ),
                )
            )

        # --- Choose pedestrian behavior ---
        if level == 1:
            behavior = CrossBehavior(
                start_delay=cross_delay,
                gap_accept_s=gap_accept_s,
                start_trigger=start_trigger,
            )
        elif level == 2:
            behavior = StopMidBehavior(
                start_delay=cross_delay,
                gap_accept_s=gap_accept_s,
                start_trigger=start_trigger,
            )
        else:
            behavior = StopReturnBehavior(
                start_delay=cross_delay,
                yield_duration=yield_duration,
                gap_accept_s=gap_accept_s,
                start_trigger=start_trigger,
            )

        # --- Build pedestrian actor ---
        pedestrian = Pedestrian(
            map_size=self.map_size,
            routeX=ped_rx,
            routeY=ped_ry,
            behavior=behavior,
            target_speed=pedestrian_speed,
            np_rng=np_rng,
            units=self.units,
        )
        pedestrian.traffic_role = "hazard"

        # --- Collect actors ---
        pedestrians = [pedestrian]
        vehicles = []

        # ==========================================================
        # --- Level 4: Add rear vehicle to increase challenge
        # ==========================================================
        if level >= 4:
            rear_gap_m = kwargs.get("rear_gap", float(np_rng.uniform(6.0, 10.0)))
            rear_gap_px = self.m_to_px(rear_gap_m)
            rear_start_x = start_x - rear_gap_px * fx
            rear_start_y = start_y - rear_gap_px * fy
            rear_speed = kwargs.get(
                "rear_speed", max(ego_speed - float(np_rng.uniform(1.0, 3.0)), 4.0)
            )
            rear_rx, rear_ry = oriented_route_surface(
                rear_start_x,
                rear_start_y,
                heading_rad,
                length_m=scripted_route_length_m(rear_speed),
                step_m=5.0,
                metric=self.metric,
            )

            rear_vehicle = Vehicle(
                map_size=self.map_size,
                routeX=rear_rx,
                routeY=rear_ry,
                target_speed=rear_speed,
                behavior=None,
                np_rng=np_rng,
                units=self.units,
            )
            # In non-reactive controls, background rear traffic must not react to the ego.
            background_reacts_to_ego = bool(
                kwargs.get("background_reacts_to_ego", trigger_mode == "reactive")
            )
            rear_vehicle.reacts_to_ego = background_reacts_to_ego
            vehicles.append(rear_vehicle)

        self.last_loaded_context = {
            "trigger_mode": trigger_mode,
            "map_name": self.map_name,
            "corridor_id": corridor_id,
            "heading_rad": float(heading_rad),
        }
        return {
            "agent": (ego_rx, ego_ry, ego_speed, ego_speed),
            "vehicle": vehicles,
            "pedestrian": pedestrians,
            "target": [],
            "traffic_light": [],
        }, len_route
