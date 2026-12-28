"""Stage 4 multi-town CLI & tooling tests."""

from __future__ import annotations

import os

import pytest

from CarlaBEV.cli.main import main as cli_main
from CarlaBEV.envs.geometry import SUPPORTED_MAPS
from CarlaBEV.tools.build_lane_graph import main as build_lane_graph_main
from CarlaBEV.tools.build_scene_library import build_scene_library
from CarlaBEV.tools.validate_replay import main as validate_replay_main
from CarlaBEV.tools.validate_simulator_semantics import check_lane_graphs


@pytest.fixture(scope="module", autouse=True)
def _headless_pygame():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")


def test_build_lane_graph_cli_all_towns():
    assert build_lane_graph_main(["--town", "all"]) == 0
    assert cli_main(["graph", "build", "--town", "Town02"]) == 0


def test_validate_simulator_semantics_lane_graphs_check():
    res = check_lane_graphs()
    assert res.status == "PASS", res.message
    for town in SUPPORTED_MAPS:
        assert town in res.message


@pytest.mark.parametrize("town", ("Town02", "Town05", "Town10HD"))
def test_build_scene_library_multi_town(town: str, tmp_path):
    db_path = str(tmp_path / f"{town.lower()}_lib.db")
    summary = build_scene_library(
        episodes=2,
        map_name=town,
        difficulty_preset_id="easy",
        scene_library_path=db_path,
    )
    assert summary["map_name"] == town
    assert summary["episodes"] == 2
    assert summary["misses"] == 2
    assert summary["unique_scene_keys"] == 2


@pytest.mark.parametrize("town", ("Town02", "Town07", "Town10HD"))
def test_validate_replay_cli_multi_town(town: str):
    rc = validate_replay_main(
        [
            "--town",
            town,
            "--runs",
            "2",
            "--steps",
            "15",
            "--isolation",
            "in-process",
            "--quiet",
        ]
    )
    assert rc == 0


def test_visualize_lane_graph_build_figure_multi_town():
    pytest.importorskip("plotly")
    from CarlaBEV.tools.visualize_lane_graph import build_figure

    fig = build_figure(town_name="Town02", show_background=True, show_arrows=False)
    assert "Town02" in fig.layout.title.text
