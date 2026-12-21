from CarlaBEV.src.scenes.scenarios import Scenario, validate_trigger_mode
from CarlaBEV.src.actors.vehicle import Vehicle
from CarlaBEV.src.actors.pedestrian import Pedestrian
from CarlaBEV.src.actors.behavior.framework import (
    AnyOf,
    EgoNearLineM,
    EgoTimeToLineBelowS,
    Trigger,
    trigger_from_spec,
)
from CarlaBEV.src.scenes.utils import (
    compute_total_dist_m,
    scripted_route_length_m,
    straight_route_surface,
)

from CarlaBEV.src.actors.behavior.jaywalk import (
    CrossBehavior,
    StopMidBehavior,
    StopReturnBehavior,
)
import numpy as np


class JaywalkScenario(Scenario):
    DEFAULT_ANCHOR_X_RAW = 6820.0
    DEFAULT_ANCHOR_Y_RAW_RANGE = (7200, 8000)

    """
    Pedestrian jaywalk scenario with progressive difficulty.

    The default anchor is expressed in the raw (1024 px) asset frame.

    Levels:
        1: Simple crossing (ped completes)
        2: Stop mid-road
        3: Stop and return
        4: Adds rear vehicle behind ego
    """

    def __init__(self, map_size=None, units=None):
        super().__init__("jaywalk", map_size, units=units)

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
        raw_lo, raw_hi = self.DEFAULT_ANCHOR_Y_RAW_RANGE
        default_y_raw = 8 * int(np_rng.integers(raw_lo // 8, raw_hi // 8))
        ego_speed = kwargs.get("ego_speed", float(np_rng.uniform(8.0, 14.0)))
        ped_x_base, ego_start_y = self.resolve_anchor(
            kwargs, (self.DEFAULT_ANCHOR_X_RAW, default_y_raw)
        )
        ego_start_y = int(round(ego_start_y))
        curb_right_px = self.m_to_px(3.5)
        curb_left_px = self.m_to_px(6.5)
        cross_offset_m = kwargs.get("cross_offset", float(np_rng.uniform(-3.0, 3.0)))
        cross_delay = kwargs.get("cross_delay", float(np_rng.uniform(1.0, 2.5)))
        pedestrian_speed = kwargs.get(
            "pedestrian_speed", float(np_rng.uniform(1.2, 2.2))
        )
        ego_step = self.m_to_px(5.0)
        yield_duration = kwargs.get("yield_duration", float(np_rng.uniform(0.8, 1.6)))
        # Optional gap acceptance: the pedestrian waits at the curb until no
        # vehicle (incl. the ego) would reach it within this TTC. None/0 = jaywalk regardless.
        gap_accept_s = kwargs.get("gap_accept_s", None) or None

        # === Ego vehicle path (75 m straight northbound) ===
        ego_rx = [ped_x_base] * 16
        ego_ry = [ego_start_y - i * ego_step for i in range(16)]

        len_route = compute_total_dist_m(np.array([ego_rx, ego_ry]), metric=self.metric)
        # === Pedestrian path (cross from right sidewalk to left sidewalk) ===
        cross_offset = self.m_to_px(cross_offset_m)
        ped_start_x = ped_x_base + curb_right_px + cross_offset
        ped_end_x = ped_x_base - curb_left_px + cross_offset
        ped_y = ego_ry[5] + self.m_to_px(float(np_rng.uniform(-2.0, 2.0)))

        ped_rx = np.linspace(ped_start_x, ped_end_x, 20)
        ped_ry = np.ones_like(ped_rx) * ped_y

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
            # World-fixed crosswalk line covering the full 8 m road width at ped_y.
            line_x0 = min(ped_end_x, ped_x_base - curb_left_px)
            line_x1 = max(ped_start_x, ped_x_base + curb_right_px)
            line_p0_m = self.metric.surface_to_meters((line_x0, ped_y))
            line_p1_m = self.metric.surface_to_meters((line_x1, ped_y))
            # Match pedestrian curb-to-lane arrival time, capped below initial ego ETA
            # so braking from t=0 prevents premature firing while nominal driving fires.
            lateral_to_lane_m = max(
                1.0,
                abs(self.metric.distance_surface_to_meters(ped_start_x - ped_x_base))
                - 0.9,
            )
            ego_to_line_m = abs(
                self.metric.distance_surface_to_meters(ego_ry[0] - ped_y)
            )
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
        elif level == 3:
            behavior = StopReturnBehavior(
                start_delay=cross_delay,
                yield_duration=yield_duration,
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
            rear_ry_start = ego_ry[0] + self.m_to_px(rear_gap_m)
            rear_speed = kwargs.get(
                "rear_speed", max(ego_speed - float(np_rng.uniform(1.0, 3.0)), 4.0)
            )
            rear_rx, rear_ry = straight_route_surface(
                ped_x_base,
                rear_ry_start,
                length_m=scripted_route_length_m(rear_speed),
                step_m=5.0,
                direction=-1,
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

        self.last_loaded_context = {"trigger_mode": trigger_mode}
        return {
            "agent": (ego_rx, ego_ry, ego_speed, ego_speed),
            "vehicle": vehicles,
            "pedestrian": pedestrians,
            "target": [],
            "traffic_light": [],
        }, len_route
