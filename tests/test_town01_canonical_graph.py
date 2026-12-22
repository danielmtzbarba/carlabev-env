import math
from collections import Counter

import networkx as nx
import numpy as np
import pytest
from scipy.spatial import cKDTree

from CarlaBEV.envs.geometry import DEFAULT_METRIC_FRAME as FRAME
from CarlaBEV.src.actors.junctions import junction_geometry
from CarlaBEV.src.planning.graph_planner import GraphPlanner
from CarlaBEV.src.planning.town01_canonical_graph import (
    build_town01_canonical_vehicle_graph,
    summarize_canonical_graph,
    validate_town01_canonical_vehicle_graph,
)


@pytest.fixture(scope="module")
def graph():
    return build_town01_canonical_vehicle_graph()


def _xy(graph, node):
    return np.array(FRAME.raw_to_meters(graph.nodes[node]["pos_raw"]))


def test_graph_is_valid_and_strongly_connected(graph):
    assert not validate_town01_canonical_vehicle_graph(graph)
    assert nx.is_strongly_connected(graph)
    summary = summarize_canonical_graph(graph)
    assert summary.junction_count == 12
    assert summary.junction_connector_count == 72


def test_every_edge_follows_the_lane_direction(graph):
    for src, dst in graph.edges:
        heading = graph.nodes[src]["heading_rad"]
        step = _xy(graph, dst) - _xy(graph, src)
        assert step @ (math.cos(heading), math.sin(heading)) > 0.0, (src, dst)


def test_traffic_keeps_right_with_lanes_four_metres_apart(graph):
    nodes = [n for n, d in graph.nodes(data=True) if d["node_kind"] == "lane"]
    xy = np.array([_xy(graph, n) for n in nodes])
    heading = np.array([graph.nodes[n]["heading_rad"] for n in nodes])
    tree = cKDTree(xy)
    offsets = []
    for point, h in zip(xy, heading):
        # y points down, so the driver's left is (sin h, -cos h).
        opposite = point + 4.0 * np.array([math.sin(h), -math.cos(h)])
        distance, index = tree.query(opposite)
        if distance < 2.0 and math.cos(heading[index] - h) < -0.99:
            across = xy[index] - point
            offsets.append(abs(across @ (math.sin(h), -math.cos(h))))
    assert len(offsets) > 0.8 * len(nodes)
    assert np.allclose(offsets, 4.0, atol=0.1)


def test_junctions_are_t_junctions_with_balanced_movements(graph):
    geometry = junction_geometry(graph)
    assert len(geometry) == 12
    assert all(len(arms) == 3 for *_, arms in geometry.values())
    movements = {
        d["connector_id"]: d["turn_class"]
        for *_, d in graph.edges(data=True)
        if d["connector_id"]
    }
    assert Counter(movements.values()) == {"left": 24, "straight": 24, "right": 24}


def test_turn_labels_match_the_screen_frame(graph):
    for connector in {
        d["connector_id"] for *_, d in graph.edges(data=True) if d["connector_id"]
    }:
        edges = [e for e in graph.edges(data=True) if e[2]["connector_id"] == connector]
        sources = {e[0] for e in edges}
        start = next(e[0] for e in edges if e[0] not in {f[1] for f in edges})
        end = next(e[1] for e in edges if e[1] not in sources)
        change = graph.nodes[end]["heading_rad"] - graph.nodes[start]["heading_rad"]
        change = (change + math.pi) % (2.0 * math.pi) - math.pi
        expected = {"right": math.pi / 2, "left": -math.pi / 2, "straight": 0.0}
        assert change == pytest.approx(expected[edges[0][2]["turn_class"]], abs=0.3)


def test_turns_are_counted_once_per_movement(graph):
    planner = GraphPlanner(graph)
    connector = next(
        d["connector_id"]
        for *_, d in graph.edges(data=True)
        if d["turn_class"] == "left"
    )
    edges = [
        (u, v) for u, v, d in graph.edges(data=True) if d["connector_id"] == connector
    ]
    path = [next(u for u, _ in edges if u not in {v for _, v in edges})]
    successor = dict(edges)
    while path[-1] in successor:
        path.append(successor[path[-1]])
    assert len(path) > 3
    metrics = planner.compute_path_route_metrics(path)
    assert metrics["turn_count"] == 1
    assert metrics["has_left_turn"] and not metrics["has_right_turn"]


def test_destinations_respect_the_driving_distance(graph):
    planner = GraphPlanner(graph)
    start = next(n for n, d in graph.nodes(data=True) if d["node_kind"] == "lane")
    lengths = nx.single_source_dijkstra_path_length(graph, start, weight="length_m")
    ends = planner.destinations(start, planner.nodes["vehicle"], 30.0, 300.0)
    assert ends and all(30.0 <= lengths[n] <= 300.0 for n in ends)
    assert set(ends) == {
        n for n in planner.nodes["vehicle"] if 30.0 <= lengths[n] <= 300.0
    }


def test_visualizer_builds_a_figure(graph):
    pytest.importorskip("plotly")
    from CarlaBEV.tools.visualize_town01_canonical_graph import build_figure

    junction_id = next(iter(junction_geometry(graph)))
    assert build_figure(show_background=False, junction_id=junction_id).data
