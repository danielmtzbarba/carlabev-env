from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from CarlaBEV.src.actors.behavior.framework import (
    AnyOf,
    EgoNearLineM,
    EgoTimeToLineBelowS,
    Trigger,
    trigger_from_spec,
)
from CarlaBEV.src.actors.behavior.red_light_runner import RedLightRunnerBehavior
from CarlaBEV.src.actors.junctions import junction_geometry
from CarlaBEV.src.actors.traffic_light import TrafficLight, TrafficLightState
from CarlaBEV.src.actors.vehicle import Vehicle
from CarlaBEV.src.planning.lane_graph import load_lane_graph
from CarlaBEV.src.scenes.scenarios import Scenario, validate_trigger_mode
from CarlaBEV.src.scenes.signals import SignalStopSpec, load_map_signals
from CarlaBEV.src.scenes.utils import compute_total_dist_m

_HEADING_TO_START_DIR = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
}
_OPPOSITE_HEADING = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
}
_PERP_HEADINGS = {
    "north": ("east", "west"),
    "south": ("east", "west"),
    "east": ("north", "south"),
    "west": ("north", "south"),
}
_PREFERRED_EGO_HEADINGS = ("north", "south", "east", "west")


@dataclass(frozen=True)
class _JunctionTemplate:
    index: int
    junction_id: str
    center_raw: tuple[float, float]
    center_surface: tuple[float, float]
    conflict_m: tuple[float, float]
    ego_start_dir: str
    ego_end_dir: str
    adv_start_dir: str
    adv_end_dir: str
    ego_stop: SignalStopSpec
    adv_stop: SignalStopSpec
    ego_rx: tuple[float, ...]
    ego_ry: tuple[float, ...]
    adv_rx: tuple[float, ...]
    adv_ry: tuple[float, ...]
    adv_wait_rx: tuple[float, ...]
    adv_wait_ry: tuple[float, ...]
    ego_to_conflict_m: float
    adv_to_conflict_m: float
    adv_wait_to_conflict_m: float
    adv_wait_eta_s: float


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
    target_idx: int,
    target_dist_m: float,
    mpp: float,
) -> tuple[list[float], list[float], float]:
    """Keep the adversary starting ``target_dist_m`` upstream of ``target_idx``."""
    arc = _polyline_arc_lengths(rx, ry, mpp)
    j_dist = float(arc[target_idx])
    if j_dist <= target_dist_m + 1.0 or target_idx < 2:
        return list(rx), list(ry), j_dist
    cut_s = j_dist - target_dist_m
    seg_idx = int(np.searchsorted(arc, cut_s, side="right")) - 1
    seg_idx = max(0, min(seg_idx, target_idx - 1))
    s0, s1 = float(arc[seg_idx]), float(arc[seg_idx + 1])
    frac = 0.0 if s1 <= s0 + 1e-9 else (cut_s - s0) / (s1 - s0)
    x0 = float(rx[seg_idx]) + frac * (float(rx[seg_idx + 1]) - float(rx[seg_idx]))
    y0 = float(ry[seg_idx]) + frac * (float(ry[seg_idx + 1]) - float(ry[seg_idx]))
    new_rx = [x0] + [float(v) for v in rx[seg_idx + 1 :]]
    new_ry = [y0] + [float(v) for v in ry[seg_idx + 1 :]]
    return new_rx, new_ry, float(target_dist_m)


def _walk_upstream(graph, start_node: str, target_m: float) -> list[str]:
    """Walk upstream along the straight approach road (stops before curves or prior junctions)."""
    nodes = [start_node]
    visited = {start_node}
    ref_heading = float(graph.nodes[start_node]["heading_rad"])
    dist = 0.0
    cur = start_node
    while dist < target_m:
        preds = [
            p
            for p in graph.predecessors(cur)
            if p not in visited and graph.edges[p, cur].get("edge_kind") == "forward"
        ]
        if not preds:
            break
        nxt = preds[0]
        h = float(graph.nodes[nxt]["heading_rad"])
        dh = abs((h - ref_heading + math.pi) % (2.0 * math.pi) - math.pi)
        if dh > math.radians(15.0) and dist >= 20.0:
            break
        dist += float(graph.edges[nxt, cur].get("length_m", 0.0))
        nodes.append(nxt)
        visited.add(nxt)
        cur = nxt
    nodes.reverse()
    return nodes


def _walk_downstream(graph, start_node: str, target_m: float) -> list[str]:
    nodes = [start_node]
    visited = {start_node}
    dist = 0.0
    cur = start_node
    while dist < target_m:
        succs = [
            s
            for s in graph.successors(cur)
            if s not in visited and graph.edges[cur, s].get("edge_kind") == "forward"
        ]
        if not succs:
            succs = [
                s
                for s in graph.successors(cur)
                if s not in visited
                and graph.edges[cur, s].get("turn_class") == "straight"
            ]
        if not succs:
            succs = [s for s in graph.successors(cur) if s not in visited]
        if not succs:
            break
        nxt = succs[0]
        dist += float(graph.edges[cur, nxt].get("length_m", 0.0))
        nodes.append(nxt)
        visited.add(nxt)
        cur = nxt
    return nodes


def _connector_chains(graph, entry_node: str) -> list[tuple[str, list[str]]]:
    chains: list[tuple[str, list[str]]] = []
    for nxt in graph.successors(entry_node):
        ed = graph.edges[entry_node, nxt]
        if ed.get("edge_kind") != "junction_connector":
            continue
        cid = ed.get("connector_id")
        turn = str(ed.get("turn_class", "straight"))
        chain = [entry_node, nxt]
        cur = nxt
        while graph.nodes[cur].get("node_kind") == "junction_internal":
            nxts = [
                s
                for s in graph.successors(cur)
                if graph.edges[cur, s].get("connector_id") == cid
            ]
            if not nxts:
                break
            cur = nxts[0]
            chain.append(cur)
        chains.append((turn, chain))
    return chains


def _heading_name_from_rad(yaw_rad: float) -> str:
    dx, dy = math.cos(yaw_rad), math.sin(yaw_rad)
    if abs(dx) >= abs(dy):
        return "east" if dx >= 0.0 else "west"
    return "south" if dy >= 0.0 else "north"


def _measure_vehicle_eta_s(
    rx: list[float],
    ry: list[float],
    conflict_m: tuple[float, float],
    *,
    map_size: int,
    units,
    target_speed: float = 12.0,
    dt_s: float = 0.1,
    max_s: float = 12.0,
) -> float:
    """Measure exact simulated standing-start launch-to-conflict time for the adversary."""
    delay_s = dt_s
    probe = Vehicle(
        map_size=map_size,
        routeX=list(rx),
        routeY=list(ry),
        target_speed=float(target_speed),
        behavior=RedLightRunnerBehavior(start_delay=delay_s),
        units=units,
    )
    probe.obeys_signals = False
    probe.yields_at_junctions = False
    probe.spawn_jitter_m = (0.0, 0.0)
    probe.reset()
    cx, cy = conflict_m
    best_d = float("inf")
    best_t = 4.0
    steps = int(round(max_s / dt_s))
    for step in range(1, steps + 1):
        t = step * dt_s
        probe.step(t, dt_s, other_actors=None)
        d = math.hypot(probe._controller.x_m - cx, probe._controller.y_m - cy)
        if d < best_d:
            best_d = d
            best_t = max(dt_s, t - delay_s)
        elif d > best_d + 2.0 and t > delay_s + 0.5:
            break
    return float(best_t)


def _are_crossing_headings(yaw_a: float, yaw_b: float) -> bool:
    """Return True when two approach headings cross at roughly 90 degrees (45..135 deg)."""
    diff = abs((yaw_a - yaw_b + math.pi) % (2.0 * math.pi) - math.pi)
    return math.radians(45.0) <= diff <= math.radians(135.0)


def _stop_heading_name(stop: SignalStopSpec) -> str:
    if stop.controls_heading is not None:
        return stop.controls_heading
    return _heading_name_from_rad(stop.heading_rad)


class RedLightRunningScenario(Scenario):
    """
    Scenario where a perpendicular adversary runs a red light at a signalised
    junction while the ego has green, built directly from the canonical CARLA
    lane graph and exported traffic-light data.
    """

    _TEMPLATE_CACHE: dict[tuple[object, ...], list[_JunctionTemplate]] = {}

    def __init__(self, map_size=None, map_name="Town01", units=None):
        super().__init__("red_light_runner", map_size, units=units)
        self.map_name = map_name
        graph = load_lane_graph(self.map_name)
        geom = junction_geometry(graph)
        signals = load_map_signals(self.map_name)
        self._junction_ids = sorted(
            (jid for jid in signals.by_junction if jid in geom),
            key=lambda j: int(j) if j.isdigit() else j,
        )
        # Intersection centres as (raw_y, raw_x) in the raw 1024-px frame.
        self.intersections = [
            (float(geom[jid][1]), float(geom[jid][0])) for jid in self._junction_ids
        ]

    def _raw_xy(self, intersection):
        raw_y, raw_x = intersection
        return np.array([float(raw_x), float(raw_y)], dtype=float)

    def _nodes_to_surface_xy(
        self, graph, nodes: list[str]
    ) -> tuple[list[float], list[float]]:
        rx: list[float] = []
        ry: list[float] = []
        for node_id in nodes:
            sx, sy = self.metric.raw_to_surface(graph.nodes[node_id]["pos_raw"])
            rx.append(float(sx))
            ry.append(float(sy))
        return rx, ry

    def _junction_templates(self) -> list[_JunctionTemplate]:
        npc_motion = self.units.npc_motion
        cache_key = (
            str(self.map_name),
            int(self.metric.surface_size),
            float(self.metric.visible_meters),
            str(npc_motion.route_geometry),
            float(npc_motion.fillet_target_radius_m),
            float(npc_motion.curve_lat_accel_mps2),
        )
        cached = self._TEMPLATE_CACHE.get(cache_key)
        if cached is not None:
            return cached

        graph = load_lane_graph(self.map_name)
        geom = junction_geometry(graph)
        signals = load_map_signals(self.map_name)
        mpp = float(self.metric.meters_per_pixel)

        entries_by_junc: dict[str, dict[str, str]] = {}
        for node_id, data in graph.nodes(data=True):
            if data.get("node_kind") != "junction_entry":
                continue
            jid = data.get("junction_id")
            if jid is None:
                continue
            lane_key = f"{data['canonical_road_id']}:{data['canonical_lane_id']}"
            entries_by_junc.setdefault(str(jid), {})[lane_key] = node_id

        templates: list[_JunctionTemplate] = []
        for idx, jid in enumerate(self._junction_ids):
            stops = {s.lane: s for s in signals.by_junction.get(jid, ())}
            entries = entries_by_junc.get(jid, {})
            if not stops or not entries:
                continue

            cx_raw, cy_raw, _ = geom[jid]
            center_raw = (float(cx_raw), float(cy_raw))
            center_surface_arr = self.metric.raw_to_surface(center_raw)
            center_surface = (
                float(center_surface_arr[0]),
                float(center_surface_arr[1]),
            )

            ordered_stops = sorted(
                (s for lane, s in stops.items() if lane in entries),
                key=lambda s: (
                    _PREFERRED_EGO_HEADINGS.index(_stop_heading_name(s))
                    if _stop_heading_name(s) in _PREFERRED_EGO_HEADINGS
                    else 99,
                    s.lane,
                ),
            )

            # Evaluate all intersecting straight-ego + perpendicular-adversary pairs
            # and prefer true cross-lane cut-ins (adversary exiting opposite or
            # perpendicular to ego) over same-direction trailing merges.
            best_pair = None
            best_rank = None
            for e_order, e_stop in enumerate(ordered_stops):
                e_entry = entries[e_stop.lane]
                e_heading_name = _stop_heading_name(e_stop)
                for e_turn, e_chain in _connector_chains(graph, e_entry):
                    if e_turn != "straight":
                        continue
                    e_chain_pts = np.array(
                        [
                            self.metric.raw_to_meters(graph.nodes[n]["pos_raw"])
                            for n in e_chain
                        ],
                        dtype=float,
                    )
                    for a_stop in ordered_stops:
                        if not _are_crossing_headings(
                            e_stop.heading_rad, a_stop.heading_rad
                        ):
                            continue
                        a_entry = entries[a_stop.lane]
                        for a_turn, a_chain in _connector_chains(graph, a_entry):
                            a_chain_pts = np.array(
                                [
                                    self.metric.raw_to_meters(graph.nodes[n]["pos_raw"])
                                    for n in a_chain
                                ],
                                dtype=float,
                            )
                            dists = np.linalg.norm(
                                e_chain_pts[:, None, :] - a_chain_pts[None, :, :],
                                axis=-1,
                            )
                            flat_min = int(np.argmin(dists))
                            ei, ai = divmod(flat_min, dists.shape[1])
                            sep = float(dists[ei, ai])
                            if sep >= 3.0:
                                continue
                            adv_exit_dir = _heading_name_from_rad(
                                float(graph.nodes[a_chain[-1]]["heading_rad"])
                            )
                            # True perpendicular / opposite crossing beats trailing merge.
                            is_true_crossing = adv_exit_dir != e_heading_name
                            rank = (
                                0 if is_true_crossing else 1,
                                e_order,
                                round(sep, 2),
                            )
                            if best_rank is None or rank < best_rank:
                                best_rank = rank
                                conflict_pt = 0.5 * (e_chain_pts[ei] + a_chain_pts[ai])
                                best_pair = (
                                    e_stop,
                                    e_entry,
                                    e_chain,
                                    a_stop,
                                    a_entry,
                                    a_chain,
                                    adv_exit_dir,
                                    (float(conflict_pt[0]), float(conflict_pt[1])),
                                )

            if best_pair is None:
                continue

            (
                e_stop,
                e_entry,
                e_chain,
                a_stop,
                a_entry,
                a_chain,
                adv_exit_dir,
                conflict_m,
            ) = best_pair

            ego_up = _walk_upstream(graph, e_entry, target_m=46.0)
            ego_down = _walk_downstream(graph, e_chain[-1], target_m=36.0)
            ego_nodes = ego_up[:-1] + e_chain + ego_down[1:]

            adv_up = _walk_upstream(graph, a_entry, target_m=36.0)
            adv_down = _walk_downstream(graph, a_chain[-1], target_m=80.0)
            adv_nodes = adv_up[:-1] + a_chain + adv_down[1:]

            erx, ery = self._nodes_to_surface_xy(graph, ego_nodes)
            arx, ary = self._nodes_to_surface_xy(graph, adv_nodes)
            epts = np.column_stack([np.asarray(erx) * mpp, np.asarray(ery) * mpp])
            apts = np.column_stack([np.asarray(arx) * mpp, np.asarray(ary) * mpp])
            c_arr = np.asarray(conflict_m, dtype=float)
            e_idx = int(np.argmin(np.linalg.norm(epts - c_arr, axis=1)))
            a_idx = int(np.argmin(np.linalg.norm(apts - c_arr, axis=1)))
            earc = _polyline_arc_lengths(erx, ery, mpp)
            aarc = _polyline_arc_lengths(arx, ary, mpp)

            # Place waiting adversary near its stop line (capped at 13.0 m from
            # the conflict point so launch-to-conflict stays brisk <= ~3.8 s).
            stop_arr = np.array([a_stop.sim_x_m, a_stop.sim_y_m], dtype=float)
            stop_idx = int(np.argmin(np.linalg.norm(apts - stop_arr, axis=1)))
            stop_to_conflict_m = max(0.0, float(aarc[a_idx] - aarc[stop_idx]))
            wait_dist_m = min(max(stop_to_conflict_m + 0.5, 9.0), 13.0)
            wait_rx, wait_ry, wait_actual_m = _trim_route_start_to_distance(
                arx, ary, a_idx, target_dist_m=wait_dist_m, mpp=mpp
            )
            adv_wait_eta_s = _measure_vehicle_eta_s(
                wait_rx,
                wait_ry,
                conflict_m,
                map_size=self.map_size,
                units=self.units,
            )

            templates.append(
                _JunctionTemplate(
                    index=idx,
                    junction_id=str(jid),
                    center_raw=center_raw,
                    center_surface=center_surface,
                    conflict_m=conflict_m,
                    ego_start_dir=_HEADING_TO_START_DIR[_stop_heading_name(e_stop)],
                    ego_end_dir=_stop_heading_name(e_stop),
                    adv_start_dir=_HEADING_TO_START_DIR[_stop_heading_name(a_stop)],
                    adv_end_dir=adv_exit_dir,
                    ego_stop=e_stop,
                    adv_stop=a_stop,
                    ego_rx=tuple(erx),
                    ego_ry=tuple(ery),
                    adv_rx=tuple(arx),
                    adv_ry=tuple(ary),
                    adv_wait_rx=tuple(wait_rx),
                    adv_wait_ry=tuple(wait_ry),
                    ego_to_conflict_m=float(earc[e_idx]),
                    adv_to_conflict_m=float(aarc[a_idx]),
                    adv_wait_to_conflict_m=float(wait_actual_m),
                    adv_wait_eta_s=float(adv_wait_eta_s),
                )
            )

        if not templates:
            raise RuntimeError(
                f"No valid signalized junction templates found for red_light_runner on {self.map_name}."
            )
        self._TEMPLATE_CACHE[cache_key] = templates
        return templates

    def _select_template(
        self,
        *,
        intersection_index=None,
        junction_id=None,
        anchor_x=None,
        anchor_y=None,
        anchor_frame_size=None,
        np_rng=None,
    ) -> _JunctionTemplate:
        templates = self._junction_templates()
        by_idx = {tpl.index: tpl for tpl in templates}
        by_jid = {tpl.junction_id: tpl for tpl in templates}
        if junction_id is not None:
            key = str(junction_id)
            if key not in by_jid:
                raise KeyError(
                    f"Unknown junction_id {junction_id!r} for red_light_runner on {self.map_name}."
                )
            return by_jid[key]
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
        return templates[0]

    def _build_stop_line_from_spec(
        self, stop: SignalStopSpec, signal_state: int, cycle=None
    ) -> TrafficLight:
        pos_x, pos_y = self.metric.meters_to_surface((stop.sim_x_m, stop.sim_y_m))
        length_px = max(2.0, self.metric.distance_meters_to_surface(stop.width_m))
        return TrafficLight(
            pos_x=float(pos_x),
            pos_y=float(pos_y),
            map_size=self.map_size,
            orientation=stop.orientation,
            signal_state=signal_state,
            length=length_px,
            units=self.units,
            controls_heading=stop.controls_heading,
            controls_yaw=(
                None if stop.controls_heading is not None else stop.heading_rad
            ),
            cycle=cycle,
            light_id=stop.light_id,
            group_id=stop.group_id,
            junction_id=stop.junction_id,
            lane=stop.lane,
        )

    def _crossing_line_m(
        self, template: _JunctionTemplate, half_width_m: float = 5.5
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """World-fixed crossing line segment spanning the ego's road at the conflict point."""
        cx, cy = template.conflict_m
        yaw = float(template.ego_stop.heading_rad)
        rx, ry = -math.sin(yaw), math.cos(yaw)
        return (
            (cx - half_width_m * rx, cy - half_width_m * ry),
            (cx + half_width_m * rx, cy + half_width_m * ry),
        )

    def sample(self, level: int = 1, **kwargs):
        if "config_file" in kwargs and kwargs.get("config_file"):
            return super().sample(level=level, **kwargs)

        trigger_mode = validate_trigger_mode(kwargs.get("trigger_mode", "non_reactive"))
        np_rng = kwargs.get("np_rng")
        anchor_y = kwargs.get("anchor_y", None)
        anchor_x = kwargs.get("anchor_x", None)
        intersection_index = kwargs.get("intersection_index", None)
        junction_id = kwargs.get("junction_id", None)

        template = self._select_template(
            intersection_index=intersection_index,
            junction_id=junction_id,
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
        else:
            adv_rx = list(template.adv_wait_rx)
            adv_ry = list(template.adv_wait_ry)

        t_adv_from_rest = template.adv_wait_eta_s
        ego_eta_s = template.ego_to_conflict_m / max(ego_speed, 1.0)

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
            default_trigger_t = min(t_adv_from_rest + 0.25, max(1.0, 0.96 * ego_eta_s))
            trigger_time_s = float(kwargs.get("trigger_time_s", default_trigger_t))
            trigger_distance_m = float(
                kwargs.get(
                    "trigger_distance_m",
                    min(16.0, 0.45 * template.ego_to_conflict_m),
                )
            )
            launch_trigger = AnyOf(
                (
                    EgoTimeToLineBelowS(
                        p0_m=p0_m,
                        p1_m=p1_m,
                        seconds=trigger_time_s,
                        max_distance_m=max(60.0, template.ego_to_conflict_m),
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
                launch_delay = max(0.1, ego_eta_s - t_adv_from_rest)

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
        adversary.obeys_signals = False
        adversary.yields_at_junctions = False
        adversary.traffic_role = "hazard"
        adversary.reacts_to_ego = bool(
            kwargs.get("background_reacts_to_ego", trigger_mode == "reactive")
        )

        tl_ego = self._build_stop_line_from_spec(
            template.ego_stop, signal_state=TrafficLightState.GREEN
        )
        tl_adv = self._build_stop_line_from_spec(
            template.adv_stop, signal_state=TrafficLightState.RED
        )

        self.last_loaded_context = {
            "trigger_mode": trigger_mode,
            "intersection_index": int(template.index),
            "junction_id": str(template.junction_id),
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
