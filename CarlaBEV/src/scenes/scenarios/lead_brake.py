import math

import numpy as np

from CarlaBEV.envs.geometry import MetricFrame
from CarlaBEV.src.actors.behavior.framework import (
    EgoTimeHeadwayBelowS,
    Trigger,
    trigger_from_spec,
)
from CarlaBEV.src.actors.behavior.lead_brake import LeadBrakeBehavior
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


class LeadBrakeScenario(Scenario):
    """
    Ego follows a lead vehicle which brakes after some delay.
    Extended with optional left-lane and rear vehicles for progressive difficulty.

    Samples oriented straight drivable corridors from the town's lane graph
    (or uses an explicit northbound anchor when ``anchor`` / ``anchor_x`` /
    ``anchor_y`` is supplied).
    """

    # Default ego start anchor in the raw (1024 px) asset frame (explicit override fallback).
    DEFAULT_ANCHOR_X_RAW = 6820.0
    DEFAULT_ANCHOR_Y_RAW_RANGE = (7200, 8000)

    def __init__(
        self, map_size=None, map_name: str = MetricFrame.DEFAULT_MAP_NAME, units=None
    ):
        super().__init__("lead_brake", map_size, units=units)
        self.map_name = str(map_name)

    def _has_explicit_anchor(self, kwargs: dict) -> bool:
        return any(
            kwargs.get(k) is not None for k in ("anchor", "anchor_x", "anchor_y")
        )

    def _select_corridor(
        self, kwargs: dict, np_rng, *, need_left_lane: bool
    ) -> StraightCorridor:
        corridors = find_straight_corridors(self.map_name, min_length_m=100.0)
        if not corridors:
            raise RuntimeError(
                f"No straight corridors found for lead_brake on {self.map_name}."
            )
        corridor_id = kwargs.get("corridor_id")
        if corridor_id is not None:
            for c in corridors:
                if c.corridor_id == str(corridor_id):
                    return c
            raise KeyError(
                f"Unknown corridor_id {corridor_id!r} for lead_brake on {self.map_name}."
            )
        pool = (
            tuple(c for c in corridors if c.has_left_lane)
            if need_left_lane
            else corridors
        )
        if not pool:
            pool = corridors
        corridor_index = kwargs.get("corridor_index")
        if corridor_index is not None:
            return pool[int(corridor_index) % len(pool)]
        return pool[int(np_rng.integers(0, len(pool)))]

    def sample(self, level: int = 1, **kwargs):
        """
        level in {1, 2, 3, ...} determines complexity:
            1: simple lead brake (default)
            2: add left-lane vehicle (parallel traffic)
            3: add rear vehicle (follower)
        """
        if "config_file" in kwargs and kwargs.get("config_file"):
            return super().sample(level=level, **kwargs)
        trigger_mode = validate_trigger_mode(kwargs.get("trigger_mode", "non_reactive"))
        np_rng = kwargs.get("np_rng")
        if np_rng is None:
            np_rng = np.random.default_rng()

        # --- Customization Parameters (Fallback to Random) ---
        if trigger_mode == "reactive":
            lead_gap_m = kwargs.get("lead_gap", float(np_rng.uniform(16.0, 24.0)))
            ego_speed = kwargs.get("ego_speed", float(np_rng.uniform(8.0, 14.0)))
            lead_speed = kwargs.get(
                "lead_speed",
                max(5.0, ego_speed - float(np_rng.uniform(1.5, 3.5))),
            )
            brake_delay = kwargs.get("brake_delay", float(np_rng.uniform(1.5, 4.0)))
            brake_strength = kwargs.get(
                "brake_strength", float(np_rng.uniform(2.0, 6.0))
            )
        else:
            lead_gap_m = kwargs.get("lead_gap", float(np_rng.uniform(8.0, 16.0)))
            ego_speed = kwargs.get("ego_speed", float(np_rng.uniform(8.0, 16.0)))
            lead_speed = kwargs.get(
                "lead_speed", ego_speed + float(np_rng.uniform(-2.0, 2.0))
            )
            brake_delay = kwargs.get("brake_delay", float(np_rng.uniform(1.5, 4.0)))
            brake_strength = kwargs.get(
                "brake_strength", float(np_rng.uniform(2.0, 6.0))
            )

        # --- Base corridor & orientation ---
        corridor_id: str | None = None
        if self._has_explicit_anchor(kwargs):
            raw_lo, raw_hi = self.DEFAULT_ANCHOR_Y_RAW_RANGE
            default_y_raw = 8 * int(np_rng.integers(raw_lo // 8, raw_hi // 8))
            start_x, start_y = self.resolve_anchor(
                kwargs, (self.DEFAULT_ANCHOR_X_RAW, default_y_raw)
            )
            start_y = float(int(round(start_y)))
            heading_rad = -math.pi / 2.0
            left_lane_offset_m = 4.0
        else:
            corridor = self._select_corridor(
                kwargs, np_rng, need_left_lane=(level >= 2)
            )
            corridor_id = corridor.corridor_id
            heading_rad = corridor.heading_rad
            left_lane_offset_m = corridor.left_lane_offset_m
            rear_margin_m = 10.0
            slack_m = max(0.0, min(10.0, corridor.length_m - 90.0 - rear_margin_m))
            s_start_m = rear_margin_m + (
                float(np_rng.uniform(0.0, slack_m)) if slack_m > 0.0 else 0.0
            )
            sx_m = corridor.start_m[0] + s_start_m * math.cos(heading_rad)
            sy_m = corridor.start_m[1] + s_start_m * math.sin(heading_rad)
            start_x, start_y = map(float, self.metric.meters_to_surface((sx_m, sy_m)))

        fx, fy = math.cos(heading_rad), math.sin(heading_rad)
        rx_u, ry_u = -math.sin(heading_rad), math.cos(heading_rad)  # right of travel
        npc_step_m = 2.0

        # Ego path (90 m straight along corridor so timed braking always fires before goal)
        ego_rx, ego_ry = oriented_route_surface(
            start_x,
            start_y,
            heading_rad,
            length_m=90.0,
            step_m=10.0,
            metric=self.metric,
        )
        len_route = compute_total_dist_m(np.array([ego_rx, ego_ry]), metric=self.metric)

        # Lead vehicle (starts ahead of ego in the same lane)
        lead_gap_px = self.m_to_px(lead_gap_m)
        lead_start_x = start_x + lead_gap_px * fx
        lead_start_y = start_y + lead_gap_px * fy
        lead_length_m = scripted_route_length_m(
            lead_speed,
            brake_delay_s=brake_delay if trigger_mode == "non_reactive" else 12.0,
            brake_decel_mps2=brake_strength,
        )
        lead_rx, lead_ry = oriented_route_surface(
            lead_start_x,
            lead_start_y,
            heading_rad,
            length_m=lead_length_m,
            step_m=npc_step_m,
            metric=self.metric,
        )

        # --- Resolve brake trigger ---
        brake_trigger: Trigger | None = None
        custom_trigger = kwargs.get("brake_trigger")
        if custom_trigger is not None:
            brake_trigger = (
                custom_trigger
                if isinstance(custom_trigger, Trigger)
                else trigger_from_spec(custom_trigger)
            )
        elif trigger_mode == "reactive":
            initial_hw = float(lead_gap_m) / max(float(ego_speed), 1.0)
            default_hw = min(1.4, max(0.7, 0.78 * initial_hw))
            brake_headway_s = float(kwargs.get("brake_headway_s", default_hw))
            brake_trigger = EgoTimeHeadwayBelowS(
                seconds=brake_headway_s,
                lateral_margin_m=3.0,
            )

        lead_behavior = LeadBrakeBehavior(
            start_brake_t=brake_delay,
            dec_rate=brake_strength,
            brake_trigger=brake_trigger,
        )
        lead_vehicle = Vehicle(
            map_size=self.map_size,
            routeX=lead_rx,
            routeY=lead_ry,
            behavior=lead_behavior,
            target_speed=lead_speed,
            np_rng=np_rng,
            units=self.units,
        )
        lead_vehicle.traffic_role = "hazard"
        background_reacts_to_ego = bool(
            kwargs.get("background_reacts_to_ego", trigger_mode == "reactive")
        )
        lead_vehicle.reacts_to_ego = background_reacts_to_ego

        vehicles = [lead_vehicle]

        # =====================================================
        # --- Level 2: Add Left-lane Vehicle (Parallel Flow)
        # =====================================================
        if level >= 2:
            left_offset_px = self.m_to_px(left_lane_offset_m)
            left_speed = kwargs.get("left_speed", float(np_rng.uniform(10.0, 18.0)))
            left_length_m = scripted_route_length_m(left_speed)
            left_length_px = self.m_to_px(left_length_m)
            # Oncoming traffic: starts ahead in the adjacent left lane and drives opposite.
            left_start_x = start_x - left_offset_px * rx_u + left_length_px * fx
            left_start_y = start_y - left_offset_px * ry_u + left_length_px * fy
            left_rx, left_ry = oriented_route_surface(
                left_start_x,
                left_start_y,
                heading_rad + math.pi,
                length_m=left_length_m,
                step_m=5.0,
                metric=self.metric,
            )

            left_vehicle = Vehicle(
                map_size=self.map_size,
                routeX=left_rx,
                routeY=left_ry,
                target_speed=left_speed,
                behavior=None,
                np_rng=np_rng,
                units=self.units,
            )
            left_vehicle.reacts_to_ego = background_reacts_to_ego
            vehicles.append(left_vehicle)

        # =====================================================
        # --- Level 3: Add Rear Vehicle (Follower)
        # =====================================================
        if level >= 3:
            rear_gap_m = kwargs.get("rear_gap", float(np_rng.uniform(6.0, 10.0)))
            rear_gap_px = self.m_to_px(rear_gap_m)
            rear_start_x = start_x - rear_gap_px * fx
            rear_start_y = start_y - rear_gap_px * fy
            rear_speed = kwargs.get(
                "rear_speed", max(ego_speed - float(np_rng.uniform(1.0, 3.0)), 4.0)
            )

            if trigger_mode == "reactive":
                rear_rx, rear_ry = oriented_route_surface(
                    rear_start_x,
                    rear_start_y,
                    heading_rad,
                    length_m=scripted_route_length_m(rear_speed),
                    step_m=5.0,
                    metric=self.metric,
                )
                rear_behavior = None
            else:
                rear_brake_delay = kwargs.get(
                    "rear_brake_delay", float(np_rng.uniform(2.0, 5.0))
                )
                rear_rx, rear_ry = oriented_route_surface(
                    rear_start_x,
                    rear_start_y,
                    heading_rad,
                    length_m=scripted_route_length_m(
                        rear_speed,
                        brake_delay_s=rear_brake_delay,
                        brake_decel_mps2=brake_strength,
                    ),
                    step_m=npc_step_m,
                    metric=self.metric,
                )
                rear_behavior = LeadBrakeBehavior(
                    start_brake_t=rear_brake_delay, dec_rate=brake_strength
                )

            rear_vehicle = Vehicle(
                map_size=self.map_size,
                routeX=rear_rx,
                routeY=rear_ry,
                target_speed=rear_speed,
                behavior=rear_behavior,
                np_rng=np_rng,
                units=self.units,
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
            "pedestrian": [],
            "target": [],
            "traffic_light": [],
        }, len_route
