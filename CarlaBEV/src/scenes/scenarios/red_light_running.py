from __future__ import annotations

from dataclasses import dataclass
import math
import os
import pickle

import networkx as nx
import numpy as np

from CarlaBEV.envs.utils import asset_path
from CarlaBEV.src.actors.behavior.framework import (
    AnyOf,
    EgoNearLineM,
    EgoTimeToLineBelowS,
    Trigger,
    trigger_from_spec,
)
from CarlaBEV.src.actors.behavior.red_light_runner import RedLightRunnerBehavior
from CarlaBEV.src.actors.traffic_light import TrafficLight, TrafficLightState
from CarlaBEV.src.actors.vehicle import Vehicle
from CarlaBEV.src.scenes.scenarios import Scenario, validate_trigger_mode
from CarlaBEV.src.scenes.utils import compute_total_dist_m

_DIRS = ("north", "south", "east", "west")
_OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}


@dataclass(frozen=True)
class _JunctionTemplate:
    index: int
    center_raw: tuple[float, float]
    center_surface: tuple[float, float]
    ego_start_dir: str
    ego_end_dir: str
    adv_start_dir: str
    adv_end_dir: str
    ego_rx: tuple[float, ...]
    ego_ry: tuple[float, ...]
    adv_rx: tuple[float, ...]
    adv_ry: tuple[float, ...]
    ego_to_junction_m: float
    adv_to_junction_m: float


def _polyline_arc_lengths(rx, ry, mpp: float) -> np.ndarray:
    pts = np.column_stack([np.asarray(rx, dtype=float), np.asarray(ry, dtype=float)])
    pts = pts * float(mpp)
    if len(pts) < 2:
        return np.zeros(len(pts), dtype=float)
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    out = np.empty(len(pts), dtype=float)
    out[0] = 0.0
    np.cumsum(segs, out=out[1:])
    return out


def _trim_route_start_to_distance(
    rx: tuple[float, ...] | list[float],
    ry: tuple[float, ...] | list[float],
    junction_idx: int,
    target_dist_m: float,
    mpp: float,
) -> tuple[list[float], list[float], float]:
    """Keep the adversary starting ``target_dist_m`` upstream of ``junction_idx``."""
    arc = _polyline_arc_lengths(rx, ry, mpp)
    j_dist = float(arc[junction_idx])
    if j_dist <= target_dist_m + 1.0 or junction_idx < 2:
        return list(rx), list(ry), j_dist
    cut_s = j_dist - target_dist_m
    # Find the segment containing cut_s and interpolate the exact start point.
    seg_idx = int(np.searchsorted(arc, cut_s, side="right")) - 1
    seg_idx = max(0, min(seg_idx, junction_idx - 1))
    s0, s1 = float(arc[seg_idx]), float(arc[seg_idx + 1])
    frac = 0.0 if s1 <= s0 + 1e-9 else (cut_s - s0) / (s1 - s0)
    x0 = float(rx[seg_idx]) + frac * (float(rx[seg_idx + 1]) - float(rx[seg_idx]))
    y0 = float(ry[seg_idx]) + frac * (float(ry[seg_idx + 1]) - float(ry[seg_idx]))
    new_rx = [x0] + [float(v) for v in rx[seg_idx + 1 :]]
    new_ry = [y0] + [float(v) for v in ry[seg_idx + 1 :]]
    return new_rx, new_ry, float(target_dist_m)


def _time_from_rest_m(distance_m: float, cruise_mps: float, accel_mps2: float = 2.6):
    """Approximate travel time from v=0 to ``distance_m`` under constant accel + cruise."""
    v = max(float(cruise_mps), 0.5)
    a = max(float(accel_mps2), 0.5)
    t_ramp = v / a
    d_ramp = 0.5 * a * t_ramp * t_ramp
    if distance_m <= d_ramp:
        return math.sqrt(max(0.0, 2.0 * distance_m / a))
    return t_ramp + (distance_m - d_ramp) / v


class RedLightRunningScenario(Scenario):
    """
    Scenario where a perpendicular adversary runs a red light at a Town01
    signalized junction while the ego has green.
    """

    _TEMPLATE_CACHE: dict[tuple[str, int, float], list[_JunctionTemplate]] = {}
    _GRAPH_CACHE: dict[str, object] = {}

    def __init__(self, map_size=None, map_name="Town01", units=None):
        super().__init__("red_light_runner", map_size, units=units)
        self.map_name = map_name

        # Intersection coordinates (y, x) in the raw 1024-px asset frame.
        self.intersections = [
            (8642, 1564),
            (8654, 6755),
            (7250, 1552),
            (7241, 2446),
            (7242, 3652),
            (7242, 4704),
            (7257, 6773),
            (6199, 1552),
            (6197, 2439),
            (3349, 1545),
            (3350, 2456),
            (3350, 3639),
            (3335, 4714),
            (3315, 6773),
            (2456, 1563),
            (2446, 6757),
        ]
        self._graph = None
        planner_prefix = self.map_name.lower()
        self._graph_path = os.path.join(
            asset_path, self.map_name, f"{planner_prefix}-vehicles-2lanes-100.pkl"
        )

    def _load_graph(self):
        if self._graph is None:
            cached = self._GRAPH_CACHE.get(self._graph_path)
            if cached is None:
                with open(self._graph_path, "rb") as handle:
                    cached = pickle.load(handle)
                self._GRAPH_CACHE[self._graph_path] = cached
            self._graph = cached
        return self._graph

    def _raw_xy(self, intersection):
        raw_y, raw_x = intersection
        return np.array([float(raw_x), float(raw_y)], dtype=float)

    def _direction_key(self, delta):
        dx, dy = float(delta[0]), float(delta[1])
        if abs(dx) > abs(dy):
            return "east" if dx > 0 else "west"
        return "south" if dy > 0 else "north"

    def _m_to_raw(self, meters: float) -> float:
        return float(meters) / self.metric.raw_meters_per_pixel

    def _directional_counts(self, center_raw, search_radius=1200.0):
        counts = {"north": 0, "south": 0, "east": 0, "west": 0}
        graph = self._load_graph()
        for _, data in graph.nodes(data=True):
            pos = np.array(data["pos"], dtype=float)
            delta = pos - center_raw
            if np.linalg.norm(delta) >= search_radius:
                continue
            counts[self._direction_key(delta)] += 1
        return counts

    def _candidate_nodes(
        self,
        center_raw,
        direction,
        min_dist=150.0,
        max_dist=1500.0,
        target_dist_m=37.5,
    ):
        graph = self._load_graph()
        target_dist = self._m_to_raw(target_dist_m)
        corridor_bonus = 0.2
        candidates = []
        for node, data in graph.nodes(data=True):
            pos = np.array(data["pos"], dtype=float)
            delta = pos - center_raw
            dist = np.linalg.norm(delta)
            if not (min_dist <= dist <= max_dist):
                continue
            node_direction = self._direction_key(delta)
            if node_direction != direction:
                continue
            lateral = (
                abs(delta[0]) if direction in {"north", "south"} else abs(delta[1])
            )
            score = abs(dist - target_dist) + corridor_bonus * lateral
            candidates.append((score, node, pos))
        candidates.sort(key=lambda item: item[0])
        return candidates

    def _path_via_intersection(
        self, start_node, end_node, center_raw, center_threshold=180.0
    ):
        graph = self._load_graph()
        path = nx.shortest_path(
            graph, source=start_node, target=end_node, weight="cost"
        )
        coords = [np.array(graph.nodes[node]["pos"], dtype=float) for node in path]
        min_center_dist = min(np.linalg.norm(pos - center_raw) for pos in coords)
        if min_center_dist > center_threshold:
            return None
        return path, coords

    def _sample_straight_route(
        self,
        center_raw,
        start_dir,
        end_dir,
        *,
        start_target_m: float = 37.5,
        end_target_m: float = 37.5,
    ):
        start_candidates = self._candidate_nodes(
            center_raw, start_dir, target_dist_m=start_target_m
        )
        end_candidates = self._candidate_nodes(
            center_raw,
            end_dir,
            max_dist=max(1500.0, self._m_to_raw(end_target_m + 30.0)),
            target_dist_m=end_target_m,
        )
        for _, start_node, _ in start_candidates[:25]:
            for _, end_node, _ in end_candidates[:25]:
                try:
                    result = self._path_via_intersection(
                        start_node, end_node, center_raw
                    )
                except nx.NetworkXNoPath:
                    continue
                if result is None:
                    continue
                _, coords = result
                if len(coords) < 6:
                    continue
                rx = []
                ry = []
                for pos in coords:
                    pos_surface = self.metric.raw_to_surface(pos)
                    rx.append(float(pos_surface[0]))
                    ry.append(float(pos_surface[1]))
                return rx, ry
        raise RuntimeError(
            f"Unable to build a valid {start_dir}->{end_dir} route through the selected intersection."
        )

    def _junction_templates(self) -> list[_JunctionTemplate]:
        cache_key = (
            str(self.map_name),
            int(self.metric.surface_size),
            float(self.metric.visible_meters),
        )
        cached = self._TEMPLATE_CACHE.get(cache_key)
        if cached is not None:
            return cached

        mpp = float(self.metric.meters_per_pixel)
        templates: list[_JunctionTemplate] = []
        for idx, intersection in enumerate(self.intersections):
            center_raw = self._raw_xy(intersection)
            center_surface = self.metric.raw_to_surface(center_raw)
            cm = np.array([center_surface[0] * mpp, center_surface[1] * mpp])
            short_routes: dict[tuple[str, str], tuple[list[float], list[float]]] = {}
            for d1 in _DIRS:
                for d2 in _DIRS:
                    if d1 == d2:
                        continue
                    try:
                        rx, ry = self._sample_straight_route(center_raw, d1, d2)
                    except RuntimeError:
                        continue
                    length_m = compute_total_dist_m(
                        np.array([rx, ry]), metric=self.metric
                    )
                    if length_m < 120.0:
                        short_routes[(d1, d2)] = (rx, ry)

            # Pick the clean straight ego + perpendicular crossing adversary pair
            # whose paths intersect at the junction (minimum separation < 3.0 m).
            chosen = None
            for d1 in ("south", "north", "west", "east"):
                d2 = _OPPOSITE[d1]
                if (d1, d2) not in short_routes:
                    continue
                erx, ery = short_routes[(d1, d2)]
                epts = np.column_stack([np.asarray(erx) * mpp, np.asarray(ery) * mpp])
                e_j = epts[np.linalg.norm(epts - cm, axis=1) < 12.0]
                if len(e_j) == 0:
                    continue
                for a1 in ("west", "east", "south", "north"):
                    if a1 in (d1, d2):
                        continue
                    for a2 in (d1, d2):
                        if (a1, a2) not in short_routes:
                            continue
                        arx, ary = short_routes[(a1, a2)]
                        apts = np.column_stack(
                            [np.asarray(arx) * mpp, np.asarray(ary) * mpp]
                        )
                        a_j = apts[np.linalg.norm(apts - cm, axis=1) < 12.0]
                        if len(a_j) == 0:
                            continue
                        sep = float(
                            np.linalg.norm(
                                e_j[:, None, :] - a_j[None, :, :], axis=-1
                            ).min()
                        )
                        if sep < 3.0:
                            e_idx = int(np.argmin(np.linalg.norm(epts - cm, axis=1)))
                            a_idx = int(np.argmin(np.linalg.norm(apts - cm, axis=1)))
                            earc = _polyline_arc_lengths(erx, ery, mpp)
                            aarc = _polyline_arc_lengths(arx, ary, mpp)
                            chosen = _JunctionTemplate(
                                index=idx,
                                center_raw=(float(center_raw[0]), float(center_raw[1])),
                                center_surface=(
                                    float(center_surface[0]),
                                    float(center_surface[1]),
                                ),
                                ego_start_dir=d1,
                                ego_end_dir=d2,
                                adv_start_dir=a1,
                                adv_end_dir=a2,
                                ego_rx=tuple(erx),
                                ego_ry=tuple(ery),
                                adv_rx=tuple(arx),
                                adv_ry=tuple(ary),
                                ego_to_junction_m=float(earc[e_idx]),
                                adv_to_junction_m=float(aarc[a_idx]),
                            )
                            break
                    if chosen is not None:
                        break
                if chosen is not None:
                    break
            # Extend the adversary's exit leg slightly on the graph so it does not
            # brake for route-end immediately after crossing the junction.
            if chosen is not None:
                try:
                    ext_rx, ext_ry = self._sample_straight_route(
                        center_raw,
                        chosen.adv_start_dir,
                        chosen.adv_end_dir,
                        start_target_m=37.5,
                        end_target_m=80.0,
                    )
                    ext_len = compute_total_dist_m(
                        np.array([ext_rx, ext_ry]), metric=self.metric
                    )
                    if ext_len < 180.0:
                        ext_pts = np.column_stack(
                            [np.asarray(ext_rx) * mpp, np.asarray(ext_ry) * mpp]
                        )
                        ext_j = int(np.argmin(np.linalg.norm(ext_pts - cm, axis=1)))
                        ext_arc = _polyline_arc_lengths(ext_rx, ext_ry, mpp)
                        chosen = _JunctionTemplate(
                            index=chosen.index,
                            center_raw=chosen.center_raw,
                            center_surface=chosen.center_surface,
                            ego_start_dir=chosen.ego_start_dir,
                            ego_end_dir=chosen.ego_end_dir,
                            adv_start_dir=chosen.adv_start_dir,
                            adv_end_dir=chosen.adv_end_dir,
                            ego_rx=chosen.ego_rx,
                            ego_ry=chosen.ego_ry,
                            adv_rx=tuple(ext_rx),
                            adv_ry=tuple(ext_ry),
                            ego_to_junction_m=chosen.ego_to_junction_m,
                            adv_to_junction_m=float(ext_arc[ext_j]),
                        )
                except RuntimeError:
                    pass
                templates.append(chosen)

        if not templates:
            raise RuntimeError(
                "No valid signalized junction templates found for red_light_runner."
            )
        self._TEMPLATE_CACHE[cache_key] = templates
        return templates

    def _select_template(
        self,
        *,
        intersection_index=None,
        anchor_x=None,
        anchor_y=None,
        anchor_frame_size=None,
        np_rng=None,
    ) -> _JunctionTemplate:
        templates = self._junction_templates()
        by_idx = {tpl.index: tpl for tpl in templates}
        if intersection_index is not None:
            requested_idx = int(intersection_index)
            if not (0 <= requested_idx < len(self.intersections)):
                raise IndexError(
                    f"intersection_index {requested_idx} out of range for red_light_runner."
                )
            if requested_idx in by_idx:
                return by_idx[requested_idx]
            requested_center = self._raw_xy(self.intersections[requested_idx])
            return min(
                templates,
                key=lambda tpl: float(
                    np.linalg.norm(np.asarray(tpl.center_raw) - requested_center)
                ),
            )
        if anchor_x is not None and anchor_y is not None:
            frame_size = int(anchor_frame_size or self.metric.LEGACY_SURFACE_SIZE)
            anchor_raw = self.metric.surface_to_raw(
                (
                    self.metric.rescale_surface_from(float(anchor_x), frame_size),
                    self.metric.rescale_surface_from(float(anchor_y), frame_size),
                )
            )
            return min(
                templates,
                key=lambda tpl: float(
                    np.linalg.norm(np.asarray(tpl.center_raw) - anchor_raw)
                ),
            )
        if np_rng is not None:
            return templates[int(np_rng.integers(0, len(templates)))]
        return by_idx.get(8, templates[0])

    def _build_stop_line(self, center_surface, direction, signal_state, cycle=None):
        strip_offset = self.m_to_px(4.0)
        strip_length = self.m_to_px(8.0)
        strip_width = self.m_to_px(0.45) + 1.0

        if direction == "south":
            pos_x = center_surface[0]
            pos_y = center_surface[1] + strip_offset
            orientation = "horizontal"
        elif direction == "north":
            pos_x = center_surface[0]
            pos_y = center_surface[1] - strip_offset
            orientation = "horizontal"
        elif direction == "west":
            pos_x = center_surface[0] - strip_offset
            pos_y = center_surface[1]
            orientation = "vertical"
        else:
            pos_x = center_surface[0] + strip_offset
            pos_y = center_surface[1]
            orientation = "vertical"

        # A strip on the <direction> side of the junction controls traffic
        # travelling *towards* the centre, i.e. heading the opposite way.
        controls = {"south": "north", "north": "south", "west": "east", "east": "west"}[
            direction
        ]
        return TrafficLight(
            pos_x=pos_x,
            pos_y=pos_y,
            map_size=self.map_size,
            orientation=orientation,
            signal_state=signal_state,
            width=strip_width,
            length=strip_length,
            units=self.units,
            controls_heading=controls,
            cycle=cycle,
        )

    def _crossing_line_m(
        self, template: _JunctionTemplate, half_width_m: float = 5.5
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """World-fixed crossing line segment spanning the ego's road at the junction."""
        cx, cy = self.metric.surface_to_meters(template.center_surface)
        cx, cy = float(cx), float(cy)
        if template.ego_start_dir in ("south", "north"):
            return (cx - half_width_m, cy), (cx + half_width_m, cy)
        return (cx, cy - half_width_m), (cx, cy + half_width_m)

    def sample(self, level: int = 1, **kwargs):
        if "config_file" in kwargs and kwargs.get("config_file"):
            return super().sample(level=level, **kwargs)

        trigger_mode = validate_trigger_mode(kwargs.get("trigger_mode", "non_reactive"))
        np_rng = kwargs.get("np_rng")
        anchor_y = kwargs.get("anchor_y", None)
        anchor_x = kwargs.get("anchor_x", None)
        intersection_index = kwargs.get("intersection_index", None)

        template = self._select_template(
            intersection_index=intersection_index,
            anchor_x=anchor_x,
            anchor_y=anchor_y,
            anchor_frame_size=kwargs.get("anchor_frame_size"),
            np_rng=np_rng,
        )

        ego_rx = list(template.ego_rx)
        ego_ry = list(template.ego_ry)
        if "ego_speed" in kwargs and kwargs["ego_speed"] is not None:
            ego_speed = float(kwargs["ego_speed"])
        elif np_rng is not None:
            ego_speed = float(np_rng.uniform(8.0, 13.0))
        else:
            ego_speed = 10.0

        if "adv_speed" in kwargs and kwargs["adv_speed"] is not None:
            adv_speed = float(kwargs["adv_speed"])
        elif np_rng is not None:
            adv_speed = float(np_rng.uniform(10.0, 16.0))
        else:
            adv_speed = 16.0

        len_route = compute_total_dist_m(np.array([ego_rx, ego_ry]), metric=self.metric)

        mpp = float(self.metric.meters_per_pixel)
        cm = np.array(
            [template.center_surface[0] * mpp, template.center_surface[1] * mpp]
        )
        apts = np.column_stack(
            [np.asarray(template.adv_rx) * mpp, np.asarray(template.adv_ry) * mpp]
        )
        adv_j_idx = int(np.argmin(np.linalg.norm(apts - cm, axis=1)))

        # In reactive mode (and timed non-reactive runs with moving ego), place
        # the waiting adversary ~12 m upstream of the junction centre (still ~8 m
        # behind its 4 m red stop line) so its launch time matches the ego's ETA
        # even under the curve speed cap through the T-junction turn.
        explicit_immediate = trigger_mode == "non_reactive" and (
            ego_speed <= 0.1
            or (
                "launch_delay" in kwargs
                and kwargs["launch_delay"] is not None
                and float(kwargs["launch_delay"]) <= 0.0
            )
            or (np_rng is None and "launch_delay" not in kwargs)
        )
        if explicit_immediate:
            adv_rx = list(template.adv_rx)
            adv_ry = list(template.adv_ry)
            adv_dist_m = template.adv_to_junction_m
        else:
            adv_rx, adv_ry, adv_dist_m = _trim_route_start_to_distance(
                template.adv_rx,
                template.adv_ry,
                adv_j_idx,
                target_dist_m=13.0,
                mpp=mpp,
            )

        # Effective speed into the junction reflects fillet_v2's curve cap (~3.8 m/s).
        eff_adv_speed = min(adv_speed, 3.8)
        t_adv_from_rest = _time_from_rest_m(adv_dist_m, eff_adv_speed, accel_mps2=2.2)
        ego_eta_s = template.ego_to_junction_m / max(ego_speed, 1.0)

        launch_trigger: Trigger | None = None
        launch_delay = 0.0
        custom_trigger = kwargs.get("launch_trigger")
        if custom_trigger is not None:
            launch_trigger = (
                custom_trigger
                if isinstance(custom_trigger, Trigger)
                else trigger_from_spec(custom_trigger)
            )
        elif trigger_mode == "reactive":
            p0_m, p1_m = self._crossing_line_m(template)
            default_trigger_t = min(t_adv_from_rest, max(0.8, 0.78 * ego_eta_s))
            trigger_time_s = float(kwargs.get("trigger_time_s", default_trigger_t))
            trigger_distance_m = float(
                kwargs.get(
                    "trigger_distance_m", min(10.0, 0.45 * template.ego_to_junction_m)
                )
            )
            launch_trigger = AnyOf(
                (
                    EgoTimeToLineBelowS(
                        p0_m=p0_m,
                        p1_m=p1_m,
                        seconds=trigger_time_s,
                        max_distance_m=32.0,
                    ),
                    EgoNearLineM(
                        p0_m=p0_m,
                        p1_m=p1_m,
                        meters=trigger_distance_m,
                    ),
                )
            )
        else:
            if "launch_delay" in kwargs and kwargs["launch_delay"] is not None:
                launch_delay = max(0.0, float(kwargs["launch_delay"]))
            elif explicit_immediate:
                launch_delay = 0.0
            else:
                # Matched-criticality fixed timer for nominal ego speed.
                launch_delay = max(0.2, ego_eta_s - t_adv_from_rest)

        adv_behavior = RedLightRunnerBehavior(
            start_delay=launch_delay,
            launch_trigger=launch_trigger,
        )
        adversary = Vehicle(
            map_size=self.map_size,
            routeX=adv_rx,
            routeY=adv_ry,
            target_speed=adv_speed,
            behavior=adv_behavior,
            np_rng=np_rng,
            units=self.units,
        )
        # The red-light runner ignores its (red) signal and junction priority.
        adversary.obeys_signals = False
        adversary.yields_at_junctions = False
        adversary.traffic_role = "hazard"
        adversary.reacts_to_ego = bool(
            kwargs.get("background_reacts_to_ego", trigger_mode == "reactive")
        )

        tl_ego = self._build_stop_line(
            center_surface=template.center_surface,
            direction=template.ego_start_dir,
            signal_state=TrafficLightState.GREEN,
        )
        tl_adv = self._build_stop_line(
            center_surface=template.center_surface,
            direction=template.adv_start_dir,
            signal_state=TrafficLightState.RED,
        )

        self.last_loaded_context = {
            "trigger_mode": trigger_mode,
            "intersection_index": int(template.index),
            "ego_direction": f"{template.ego_start_dir}->{template.ego_end_dir}",
            "adv_direction": f"{template.adv_start_dir}->{template.adv_end_dir}",
        }
        return {
            "agent": (ego_rx, ego_ry, ego_speed, ego_speed),
            "vehicle": [adversary],
            "pedestrian": [],
            "target": [],
            "traffic_light": [tl_ego, tl_adv],
        }, len_route
