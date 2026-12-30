"""Small non-drivable patches enclosed by road are export artefacts, not walls."""

import numpy as np
import pytest

from CarlaBEV.config import (
    EnvConfig,
    RandomNavigationReset,
    build_random_navigation_options,
)
from CarlaBEV.envs import CarlaBEV
from CarlaBEV.envs.world import fill_road_islands
from CarlaBEV.policies import Autopilot
from CarlaBEV.semantics import SemanticClass

ROAD = int(SemanticClass.DRIVABLE)
WALL = int(SemanticClass.NON_DRIVABLE)
SIDEWALK = int(SemanticClass.SIDEWALK)
M_PER_PX = 0.5  # 3 m^2 = 12 px


def _road(h=20, w=20):
    return np.full((h, w), ROAD, dtype=np.uint8)


def test_single_pixel_island_is_filled():
    ids = _road()
    ids[10, 10] = WALL
    out, filled = fill_road_islands(ids, M_PER_PX)
    assert filled == 1
    assert out[10, 10] == ROAD
    assert ids[10, 10] == WALL  # input not modified


def test_three_pixel_island_is_filled():
    ids = _road()
    ids[8, 8:11] = WALL
    out, filled = fill_road_islands(ids, M_PER_PX)
    assert filled == 3
    assert (out == ROAD).all()


def test_island_larger_than_threshold_is_kept():
    ids = _road()
    ids[5:9, 5:9] = WALL  # 16 px = 4 m^2
    out, filled = fill_road_islands(ids, M_PER_PX)
    assert filled == 0
    assert (out[5:9, 5:9] == WALL).all()


def test_patch_touching_a_curb_is_kept():
    ids = _road()
    ids[:, 0:3] = SIDEWALK  # curb / sidewalk strip along the left edge
    ids[10, 3] = WALL  # small notch attached to the sidewalk
    out, filled = fill_road_islands(ids, M_PER_PX)
    assert filled == 0
    assert out[10, 3] == WALL


def test_patch_touching_the_map_border_is_kept():
    ids = _road()
    ids[0, 10] = WALL
    out, filled = fill_road_islands(ids, M_PER_PX)
    assert filled == 0
    assert out[0, 10] == WALL


def test_threshold_follows_pixel_size():
    ids = _road()
    ids[5:9, 5:9] = WALL  # 16 px: 4 m^2 at 0.5 m/px, 1 m^2 at 0.25 m/px
    _, filled = fill_road_islands(ids, 0.25)
    assert filled == 16


def _env(town, profile="discrete30_v1"):
    return CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            action_mode="discrete",
            action_profile_id=profile,
            scene_library_enabled=False,
            map_name=town,
            signals_enabled=True,
            max_episode_duration_s=150.0,
            speed_limit_mps=30.0 / 3.6,
            ego_max_speed_mps=30.0 / 3.6,
        )
    )


# Islands found in the exported 128-px rasters (px filled per town).
EXPECTED_FILLED = {
    "Town01": 0,
    "Town02": 7,
    "Town05": 1,
    "Town07": 7,
    "Town10HD": 0,
}


@pytest.mark.parametrize("town", sorted(EXPECTED_FILLED))
def test_loaded_maps_have_no_islands_left(town):
    env = _env(town)
    try:
        world = env.map
        assert world.road_islands_filled == EXPECTED_FILLED[town]
        _, again = fill_road_islands(
            world._static_ids, env.units.metric.meters_per_pixel
        )
        assert again == 0
    finally:
        env.close()


def test_town02_junction_artefact_no_longer_blocks_the_autopilot():
    # Town02, 100-250 m, no traffic, seed 3: the ego used to collide with a
    # single non-drivable pixel at (527, 488) inside the junction.
    env = _env("Town02")
    try:
        options = build_random_navigation_options(
            RandomNavigationReset(difficulty_preset_id="medium")
        )
        options.update(
            route_dist_range=[100, 250],
            num_vehicles=0,
            num_vehicles_near_ego=0,
            traffic_enabled=False,
        )
        env.reset(seed=3, options=options)
        assert env.map._static_ids[488, 527] == ROAD
        autopilot = Autopilot()
        autopilot.reset(env)
        while True:
            _, _, terminated, truncated, info = env.step(autopilot.act(env))
            if terminated or truncated:
                break
        assert not info["collision"].get("map_blocking")
        assert info["reward"].get("cause") == "success"
    finally:
        env.close()
