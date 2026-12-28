"""Stage 1 multi-town tests: assets, metric frames, map loading, signals, and canonical graphs."""

from __future__ import annotations

import os
from pathlib import Path
import warnings

import networkx as nx
import numpy as np
from PIL import Image
import pytest

from CarlaBEV.config import EnvConfig, get_env_capabilities
from CarlaBEV.envs.geometry import (
    MAP_VISIBLE_METERS,
    SUPPORTED_MAPS,
    SUPPORTED_SURFACE_SIZES,
    MetricFrame,
    visible_meters_for_map,
)
from CarlaBEV.envs.utils import asset_path, load_map
from CarlaBEV.src.managers.scene_generator import SceneGenerator
from CarlaBEV.src.planning import (
    EXCLUDED_ROAD_IDS_BY_TOWN,
    build_lane_graph,
    load_lane_graph,
    summarize_lane_graph,
    validate_lane_graph,
)
from CarlaBEV.src.planning.town01_canonical_graph import (
    build_town01_canonical_vehicle_graph,
    validate_town01_canonical_vehicle_graph,
)
from CarlaBEV.src.scenes.scene_identity import SceneGenerationConfig
from CarlaBEV.src.scenes.signals import load_map_signals
from CarlaBEV.src.units import UnitContract

EXPECTED_TOWNS = ("Town01", "Town02", "Town05", "Town07", "Town10HD")


@pytest.fixture(scope="module", autouse=True)
def _headless_pygame():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    pygame.init()


def test_supported_maps_and_metric_frames():
    assert SUPPORTED_MAPS == EXPECTED_TOWNS
    assert set(EXPECTED_TOWNS).issubset(get_env_capabilities()["maps"])
    for town in EXPECTED_TOWNS:
        assert MAP_VISIBLE_METERS[town] == 64.0
        assert visible_meters_for_map(town) == 64.0
        frame = MetricFrame.for_map(town, 128)
        assert frame.meters_per_pixel == pytest.approx(0.5)


@pytest.mark.parametrize("town", EXPECTED_TOWNS)
def test_town_assets_and_load_map(town: str):
    town_dir = Path(asset_path) / town
    prefix = town.lower()
    assert (town_dir / "NOTICE").is_file()
    assert (town_dir / f"{prefix}-lanes.json").is_file()
    assert (town_dir / f"{prefix}-lights.json").is_file()

    for size in SUPPORTED_SURFACE_SIZES:
        assert (town_dir / f"{town}-{size}-sem.png").is_file()
        assert (town_dir / f"{town}-{size}-rgb.png").is_file()
        EnvConfig(map_name=town, size=size)
        metric = MetricFrame.for_map(town, size)
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            sem_rgb, rgb_surface, pmap, labels = load_map(
                town, size, metric=metric, return_labels=True
            )
        assert sem_rgb.ndim == 3 and sem_rgb.shape[2] == 3
        assert sem_rgb.shape[:2] == labels.shape == pmap.shape
        assert rgb_surface.get_size() == (labels.shape[1], labels.shape[0])
        assert set(np.unique(labels).tolist()).issubset({0, 127, 255})


@pytest.mark.parametrize("town", EXPECTED_TOWNS)
def test_lane_graph_valid_per_town(town: str):
    graph = load_lane_graph(town)
    assert validate_lane_graph(graph) == []
    assert nx.is_strongly_connected(graph)

    summary = summarize_lane_graph(graph)
    assert summary.node_count > 500
    assert summary.edge_count > 500
    assert summary.weak_component_count == 1
    assert summary.junction_count >= 8

    excluded = EXCLUDED_ROAD_IDS_BY_TOWN.get(town, frozenset())
    for _, data in graph.nodes(data=True):
        assert data["canonical_road_id"] not in excluded

    lengths = [float(data["length_m"]) for *_, data in graph.edges(data=True)]
    assert min(lengths) > 0.0
    assert max(lengths) <= 6.0


def test_town01_backward_compat_aliases_match_generalized_builder():
    g_new = build_lane_graph("Town01")
    g_old = build_town01_canonical_vehicle_graph("Town01")
    assert validate_town01_canonical_vehicle_graph(g_old) == []
    assert list(g_new.nodes()) == list(g_old.nodes())
    assert list(g_new.edges()) == list(g_old.edges())


@pytest.mark.parametrize("town", EXPECTED_TOWNS)
def test_town_signals_and_scene_identity(town: str):
    signals = load_map_signals(town)
    assert len(signals.groups) >= 5
    assert len(signals.stops) >= 15

    cfg = EnvConfig(map_name=town, size=128)
    units = UnitContract.from_env_config(cfg)
    gen = SceneGenerator(cfg, units=units)
    ident = SceneGenerationConfig.from_environment(cfg, units, gen)

    prefix = town.lower()
    assert f"{town}/{town}-128-sem.png" in ident.asset_sha256
    assert f"{town}/{town}-1024-sem.png" in ident.asset_sha256
    assert f"{town}/{prefix}-lanes.json" in ident.asset_sha256
    assert f"{town}/{prefix}-lights.json" in ident.asset_sha256
