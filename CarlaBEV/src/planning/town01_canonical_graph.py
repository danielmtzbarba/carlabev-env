"""Backward-compatible Town01 aliases for :mod:`CarlaBEV.src.planning.lane_graph`."""

from __future__ import annotations

from CarlaBEV.src.planning.lane_graph import (
    CURVE_SPACING_M,
    DEFAULT_TOWN_NAME,
    EXCLUDED_ROAD_IDS_BY_TOWN,
    ROAD_SPACING_M,
    LaneGraphSummary as CanonicalGraphSummary,
    build_lane_graph as build_town01_canonical_vehicle_graph,
    load_lane_graph as load_canonical_vehicle_graph,
    save_lane_graph as save_town01_canonical_vehicle_graph,
    summarize_lane_graph as summarize_canonical_graph,
    validate_lane_graph as validate_town01_canonical_vehicle_graph,
)

DEFAULT_GRAPH_NAME = "town01-canonical-vehicle.pkl"

__all__ = [
    "CURVE_SPACING_M",
    "DEFAULT_GRAPH_NAME",
    "DEFAULT_TOWN_NAME",
    "EXCLUDED_ROAD_IDS_BY_TOWN",
    "ROAD_SPACING_M",
    "CanonicalGraphSummary",
    "build_town01_canonical_vehicle_graph",
    "load_canonical_vehicle_graph",
    "save_town01_canonical_vehicle_graph",
    "summarize_canonical_graph",
    "validate_town01_canonical_vehicle_graph",
]
