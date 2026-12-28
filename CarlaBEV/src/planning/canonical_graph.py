"""Build per-town vehicle graphs from CARLA lane data in ``<town>-lanes.json``.

Road lanes own the nodes on junction boundaries; a junction connector adds only
its interior points, so no two nodes share a position. Any planar-overpass
exclusions (such as Town05's elevated outer ring-road bridge) and dead-end
stubs are pruned at the lane level before retaining the largest strongly
connected component.
"""

from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np

from CarlaBEV.envs.geometry import DEFAULT_MAP_NAME, MetricFrame
from CarlaBEV.envs.utils import asset_path

DEFAULT_TOWN_NAME = DEFAULT_MAP_NAME
ROAD_SPACING_M = 4.0
CURVE_SPACING_M = 2.0

# Roads excluded from the 2D planar vehicle graph per town.
# Town05 road 37 is the elevated outer ring-road highway bridge (z = +10.03 m)
# crossing over ground-level streets 3, 9, and 24.
EXCLUDED_ROAD_IDS_BY_TOWN: dict[str, frozenset[int]] = {
    "Town05": frozenset({37}),
}


@dataclass(frozen=True)
class CanonicalGraphSummary:
    node_count: int
    edge_count: int
    weak_component_count: int
    junction_count: int
    junction_connector_count: int
    flow_groups: dict[str, int]


def _town_asset_dir(town_name: str) -> Path:
    return Path(asset_path) / town_name


def default_graph_filename(town_name: str = DEFAULT_TOWN_NAME) -> str:
    return f"{town_name.lower()}-canonical-vehicle.pkl"


def _resample(points: list, spacing: float) -> list[tuple]:
    """``(x, y, heading, s)`` at equal arc-length steps of at most ``spacing``."""
    xy = np.array([p[:2] for p in points], dtype=float)
    heading = np.unwrap([p[2] for p in points])
    s = [p[3] for p in points]
    if len(points) == 1:
        h0 = (float(heading[0]) + math.pi) % (2.0 * math.pi) - math.pi
        return [(float(xy[0, 0]), float(xy[0, 1]), h0, float(s[0] or 0.0))]
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    )
    if arc[-1] <= 1e-6:
        h0 = (float(heading[0]) + math.pi) % (2.0 * math.pi) - math.pi
        return [(float(xy[0, 0]), float(xy[0, 1]), h0, float(s[0] or 0.0))]
    if s[-1] is None:  # closing point on the next road: extend this road's s
        s[-1] = s[-2] + math.copysign(arc[-1] - arc[-2], s[-2] - s[0])
    steps = max(2, math.ceil(arc[-1] / spacing))
    at = np.linspace(0.0, arc[-1], steps + 1)
    x, y, h, s = (
        np.interp(at, arc, values) for values in (xy[:, 0], xy[:, 1], heading, s)
    )
    h = (h + math.pi) % (2.0 * math.pi) - math.pi
    return [tuple(map(float, row)) for row in zip(x, y, h, s)]


def _filter_to_main_scc(
    raw_lanes: list[dict], *, excluded_roads: frozenset[int]
) -> dict[str, dict]:
    """Filter excluded roads and restrict to the largest strongly connected component."""
    candidates = {
        lane["id"]: lane
        for lane in raw_lanes
        if lane["road_id"] not in excluded_roads
    }
    if not candidates:
        return {}

    lane_graph = nx.DiGraph()
    for key, lane in candidates.items():
        lane_graph.add_node(key)
        for successor in lane["successors"]:
            if successor in candidates:
                lane_graph.add_edge(key, successor)

    main_scc = max(nx.strongly_connected_components(lane_graph), key=len)
    if len(main_scc) == len(candidates):
        # Fast path (e.g. Town01, Town02): preserve exact lane dicts & order.
        return {
            key: (
                lane
                if all(s in main_scc for s in lane["successors"])
                else {
                    **lane,
                    "successors": [s for s in lane["successors"] if s in main_scc],
                }
            )
            for key, lane in candidates.items()
        }

    return {
        key: {
            **lane,
            "successors": [s for s in lane["successors"] if s in main_scc],
        }
        for key, lane in candidates.items()
        if key in main_scc
    }


def build_canonical_vehicle_graph(
    town_name: str = DEFAULT_TOWN_NAME,
) -> nx.DiGraph:
    """Build the strongly connected directed vehicle graph for ``town_name``."""
    metric = MetricFrame.for_map(town_name)
    path = _town_asset_dir(town_name) / f"{town_name.lower()}-lanes.json"
    raw_lanes = json.loads(path.read_text(encoding="utf-8"))["lanes"]
    excluded = EXCLUDED_ROAD_IDS_BY_TOWN.get(town_name, frozenset())
    lanes = _filter_to_main_scc(raw_lanes, excluded_roads=excluded)

    predecessors: dict[str, list[str]] = {key: [] for key in lanes}
    for key, lane in lanes.items():
        for successor in lane["successors"]:
            predecessors[successor].append(key)

    graph = nx.DiGraph()
    chains: dict[str, list[str]] = {}
    for key, lane in lanes.items():
        connector = lane["junction_id"] is not None
        curved = connector or lane["turn_class"] != "straight"
        samples = _resample(
            lane["points"], CURVE_SPACING_M if curved else ROAD_SPACING_M
        )
        after = [lanes[n]["junction_id"] for n in lane["successors"]]
        before = [lanes[n]["junction_id"] for n in predecessors[key]]
        exit_of = next((j for j in before if j is not None), None)
        entry_to = next((j for j in after if j is not None), None)
        first, last = 0, len(samples)
        if connector and len(samples) > 2:
            first, last = 1, last - 1
        elif not connector and exit_of is None and len(samples) > 1:
            first = 1  # the previous road lane already ends on this point

        chain = []
        for index in range(first, last):
            x_m, y_m, heading, s = samples[index]
            kind, junction = "lane", None
            if connector:
                kind, junction = "junction_internal", None
            elif index == 0:
                kind, junction = "junction_exit", exit_of
            elif index == len(samples) - 1 and entry_to is not None:
                kind, junction = "junction_entry", entry_to
            node_id = f"{key}:{index}"
            graph.add_node(
                node_id,
                node_id=node_id,
                pos_raw=tuple(map(float, metric.meters_to_raw((x_m, y_m)))),
                pos_surface=tuple(map(float, metric.meters_to_surface((x_m, y_m)))),
                heading_rad=heading % (2.0 * math.pi),
                node_kind=kind,
                junction_id=None if junction is None else str(junction),
                corridor_id=str(lane["road_id"]),
                legacy_lane="L" if lane["lane_id"] > 0 else "R",
                flow_group="forward_a" if lane["lane_id"] > 0 else "forward_b",
                legacy_index=index,
                confidence=1.0,
                canonical_road_id=lane["road_id"],
                canonical_section_id=None,
                canonical_lane_id=lane["lane_id"],
                canonical_s=s,
            )
            chain.append(node_id)
        chains[key] = chain

    def connect(src: str, dst: str, connector: str | None) -> None:
        length = metric.raw_to_meters(
            np.subtract(graph.nodes[dst]["pos_raw"], graph.nodes[src]["pos_raw"])
        )
        length = float(np.linalg.norm(length))
        graph.add_edge(
            src,
            dst,
            length_m=length,
            cost_m=length,
            edge_kind="forward" if connector is None else "junction_connector",
            turn_class="straight"
            if connector is None
            else lanes[connector]["turn_class"],
            connector_id=connector,
            lane_change=False,
            confidence=1.0,
        )

    for key, lane in lanes.items():
        connector = key if lane["junction_id"] is not None else None
        for src, dst in zip(chains[key], chains[key][1:]):
            connect(src, dst, connector)
        for successor in lane["successors"]:
            if lanes[successor]["junction_id"] is not None:
                connect(chains[key][-1], chains[successor][0], successor)
            else:
                connect(chains[key][-1], chains[successor][0], connector)
    return graph


def summarize_canonical_graph(graph: nx.DiGraph) -> CanonicalGraphSummary:
    flow_groups: dict[str, int] = {}
    junctions = set()
    for _, data in graph.nodes(data=True):
        flow_group = data["flow_group"]
        flow_groups[flow_group] = flow_groups.get(flow_group, 0) + 1
        if data.get("junction_id") is not None:
            junctions.add(data["junction_id"])
    return CanonicalGraphSummary(
        node_count=graph.number_of_nodes(),
        edge_count=graph.number_of_edges(),
        weak_component_count=nx.number_weakly_connected_components(graph),
        junction_count=len(junctions),
        junction_connector_count=len(
            {d["connector_id"] for *_, d in graph.edges(data=True)} - {None}
        ),
        flow_groups=flow_groups,
    )


def validate_canonical_vehicle_graph(graph: nx.DiGraph) -> list[str]:
    if not isinstance(graph, nx.DiGraph):
        return [f"Graph must be a DiGraph, got {type(graph).__name__}"]
    if graph.number_of_edges() == 0:
        return ["Canonical graph is empty."]

    problems = []
    required_node_fields = {
        "node_id",
        "pos_raw",
        "pos_surface",
        "heading_rad",
        "flow_group",
        "corridor_id",
        "node_kind",
    }
    required_edge_fields = {"length_m", "cost_m", "edge_kind", "turn_class"}
    for node_id, data in graph.nodes(data=True):
        if missing := sorted(required_node_fields - data.keys()):
            problems.append(f"Node {node_id} missing required fields: {missing}")
            break
    for src, dst, data in graph.edges(data=True):
        if missing := sorted(required_edge_fields - data.keys()):
            problems.append(f"Edge {src}->{dst} missing required fields: {missing}")
            break
        if float(data["length_m"]) <= 0.0:
            problems.append(
                f"Edge {src}->{dst} has non-positive length_m={data['length_m']}"
            )
            break
    if not nx.is_strongly_connected(graph):
        problems.append("Canonical graph is not strongly connected.")
    return problems


@lru_cache(maxsize=16)
def load_canonical_vehicle_graph(
    town_name: str = DEFAULT_TOWN_NAME,
) -> nx.DiGraph:
    """Build and cache the directed vehicle graph in memory from ``<town>-lanes.json``."""
    return build_canonical_vehicle_graph(town_name)


def save_canonical_vehicle_graph(
    *,
    town_name: str = DEFAULT_TOWN_NAME,
    output_path: str | Path | None = None,
) -> Path:
    graph = build_canonical_vehicle_graph(town_name)
    if problems := validate_canonical_vehicle_graph(graph):
        raise ValueError(f"Canonical {town_name} graph validation failed: {problems}")
    output = Path(
        output_path or _town_asset_dir(town_name) / default_graph_filename(town_name)
    )
    with output.open("wb") as handle:
        pickle.dump(graph, handle)
    return output
