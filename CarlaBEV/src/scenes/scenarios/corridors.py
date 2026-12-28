"""Per-town straight-corridor discovery for oriented high-risk scenarios.

Walks straight chains in the town's directed lane graph (including straight
junction connectors so compact urban grids such as Town05 and Town10HD yield
long corridors) and caches deterministic, drivable corridors per town.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from CarlaBEV.envs.geometry import DEFAULT_MAP_NAME, MetricFrame
from CarlaBEV.envs.utils import asset_path
from CarlaBEV.src.planning.lane_graph import load_lane_graph


@dataclass(frozen=True)
class StraightCorridor:
    """A straight drivable lane corridor in a town's metric frame."""

    corridor_id: str
    town_name: str
    start_node: str
    road_id: int
    lane_id: int
    start_m: tuple[float, float]
    heading_rad: float
    length_m: float
    lane_width_m: float
    has_left_lane: bool
    left_lane_offset_m: float


def _angle_diff(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def _load_lane_widths(town_name: str) -> dict[str, float]:
    path = Path(asset_path) / town_name / f"{town_name.lower()}-lanes.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(lane["id"]): float(lane.get("width_m", 4.0)) for lane in raw["lanes"]}


def _load_drivable_mask(town_name: str) -> np.ndarray:
    path = Path(asset_path) / town_name / f"{town_name}-128-sem.png"
    labels = np.array(Image.open(path))
    return labels == 127


def _corridor_is_drivable(
    drivable: np.ndarray,
    start_m: tuple[float, float],
    heading_rad: float,
    check_start_m: float,
    check_end_m: float,
    lateral_half_m: float = 1.0,
) -> bool:
    """Return True if the corridor strip stays on drivable pixels (127)."""
    h, w = drivable.shape
    fx, fy = math.cos(heading_rad), math.sin(heading_rad)
    rx, ry = -math.sin(heading_rad), math.cos(heading_rad)
    sx, sy = start_m
    steps = max(2, int(math.ceil((check_end_m - check_start_m) * 2.0)))
    for i in range(steps + 1):
        s = check_start_m + (check_end_m - check_start_m) * (i / steps)
        cx = sx + s * fx
        cy = sy + s * fy
        for lat in (-lateral_half_m, -0.5, 0.0, 0.5, lateral_half_m):
            px = int(round((cx + lat * rx) * 2.0))
            py = int(round((cy + lat * ry) * 2.0))
            if not (0 <= py < h and 0 <= px < w and drivable[py, px]):
                return False
    return True


def _detect_left_lane(
    node_xy: np.ndarray,
    node_headings: np.ndarray,
    start_m: tuple[float, float],
    heading_rad: float,
    default_offset_m: float,
) -> tuple[bool, float]:
    """Check for a parallel or opposing lane to the left of the corridor."""
    fx, fy = math.cos(heading_rad), math.sin(heading_rad)
    lx, ly = math.sin(heading_rad), -math.cos(heading_rad)  # left = -right
    sample_x = start_m[0] + 25.0 * fx
    sample_y = start_m[1] + 25.0 * fy
    dx = node_xy[:, 0] - sample_x
    dy = node_xy[:, 1] - sample_y
    along = dx * fx + dy * fy
    left = dx * lx + dy * ly
    mask = (np.abs(along) <= 8.0) & (left >= 2.2) & (left <= 5.5)
    if not np.any(mask):
        return False, default_offset_m
    cand_left = left[mask]
    cand_h = node_headings[mask]
    # Prefer an opposing lane (pi diff), else same-direction adjacent left lane.
    opp_diff = np.abs(((cand_h - (heading_rad + math.pi) + math.pi) % (2 * math.pi)) - math.pi)
    same_diff = np.abs(((cand_h - heading_rad + math.pi) % (2 * math.pi)) - math.pi)
    opp_mask = opp_diff <= 0.35
    if np.any(opp_mask):
        return True, float(np.median(cand_left[opp_mask]))
    same_mask = same_diff <= 0.35
    if np.any(same_mask):
        return True, float(np.median(cand_left[same_mask]))
    return False, default_offset_m


@lru_cache(maxsize=32)
def find_straight_corridors(
    town_name: str = DEFAULT_MAP_NAME,
    *,
    min_length_m: float = 100.0,
    max_yaw_dev_rad: float = 0.14,
    max_lateral_dev_m: float = 1.2,
    require_drivable: bool = True,
) -> tuple[StraightCorridor, ...]:
    """Return deterministic straight corridors of at least ``min_length_m`` in ``town_name``."""
    graph = load_lane_graph(town_name)
    metric = MetricFrame.for_map(town_name, 128)
    lane_widths = _load_lane_widths(town_name)
    drivable = _load_drivable_mask(town_name) if require_drivable else None

    all_nodes = sorted(graph.nodes())
    node_xy = np.array(
        [metric.raw_to_meters(graph.nodes[n]["pos_raw"]) for n in all_nodes],
        dtype=float,
    )
    node_headings = np.array(
        [float(graph.nodes[n]["heading_rad"]) for n in all_nodes], dtype=float
    )

    def _is_straight_edge(u: str, v: str) -> bool:
        edge = graph.edges[u, v]
        return (
            edge.get("edge_kind") == "forward"
            or edge.get("turn_class") == "straight"
        )

    def _xy(n: str) -> np.ndarray:
        return np.asarray(metric.raw_to_meters(graph.nodes[n]["pos_raw"]), dtype=float)

    corridors: list[StraightCorridor] = []
    seen_lanes: set[tuple[int, int]] = set()
    for start in all_nodes:
        start_data = graph.nodes[start]
        if start_data.get("node_kind") == "junction_internal":
            continue
        lane_pair = (
            int(start_data["canonical_road_id"]),
            int(start_data["canonical_lane_id"]),
        )
        if lane_pair in seen_lanes:
            continue

        h0 = float(start_data["heading_rad"])
        p0 = _xy(start)
        chain = [start]
        cur = start
        arc = 0.0
        while arc < min_length_m + 30.0:
            cands: list[tuple[float, str]] = []
            for nxt in graph.successors(cur):
                if nxt in chain or not _is_straight_edge(cur, nxt):
                    continue
                hn = float(graph.nodes[nxt]["heading_rad"])
                if _angle_diff(hn, h0) > max_yaw_dev_rad:
                    continue
                rel = _xy(nxt) - p0
                lat = abs(-rel[0] * math.sin(h0) + rel[1] * math.cos(h0))
                if lat <= max_lateral_dev_m:
                    cands.append((lat, nxt))
            if not cands:
                break
            cands.sort(key=lambda item: (item[0], item[1]))
            nxt = cands[0][1]
            arc += float(graph.edges[cur, nxt]["length_m"])
            chain.append(nxt)
            cur = nxt

        if arc < min_length_m:
            continue

        # Fit heading from start->end chord for clean straight-line routes.
        chord_vec = _xy(chain[-1]) - p0
        chord_len = float(np.linalg.norm(chord_vec))
        if chord_len < min_length_m * 0.98:
            continue
        heading_rad = float(math.atan2(chord_vec[1], chord_vec[0]))
        start_m = (float(p0[0]), float(p0[1]))

        if drivable is not None and not _corridor_is_drivable(
            drivable, start_m, heading_rad, 0.0, min(arc, 105.0)
        ):
            continue

        lane_key = f"{lane_pair[0]}:{lane_pair[1]}"
        lane_width_m = float(lane_widths.get(lane_key, 4.0))
        has_left, left_offset = _detect_left_lane(
            node_xy, node_headings, start_m, heading_rad, lane_width_m
        )
        seen_lanes.add(lane_pair)
        corridors.append(
            StraightCorridor(
                corridor_id=f"{town_name}:{lane_key}:{start}",
                town_name=town_name,
                start_node=start,
                road_id=lane_pair[0],
                lane_id=lane_pair[1],
                start_m=start_m,
                heading_rad=heading_rad,
                length_m=float(arc),
                lane_width_m=lane_width_m,
                has_left_lane=has_left,
                left_lane_offset_m=left_offset,
            )
        )

    if not corridors and require_drivable:
        return find_straight_corridors(
            town_name,
            min_length_m=min_length_m,
            max_yaw_dev_rad=max_yaw_dev_rad,
            max_lateral_dev_m=max_lateral_dev_m,
            require_drivable=False,
        )
    return tuple(corridors)


def oriented_route_surface(
    start_x: float,
    start_y: float,
    heading_rad: float,
    *,
    length_m: float,
    step_m: float,
    metric: MetricFrame,
) -> tuple[list[float], list[float]]:
    """Build a straight surface-frame polyline starting at ``(start_x, start_y)``."""
    n_steps = max(1, int(math.ceil(float(length_m) / float(step_m))))
    step_px = metric.distance_meters_to_surface(float(step_m))
    fx = math.cos(heading_rad)
    fy = math.sin(heading_rad)
    rx = [float(start_x + i * step_px * fx) for i in range(n_steps + 1)]
    ry = [float(start_y + i * step_px * fy) for i in range(n_steps + 1)]
    return rx, ry
