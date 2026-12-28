"""Stage 2 multi-town tests: navigation, traffic lights, Autopilot, and strict replay."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest

from CarlaBEV.config import (
    EnvConfig,
    RandomNavigationReset,
    build_random_navigation_options,
)
from CarlaBEV.envs import CarlaBEV
from CarlaBEV.envs.geometry import SUPPORTED_MAPS, MetricFrame
from CarlaBEV.policies import Autopilot, AutopilotConfig
from CarlaBEV.src.actors.junctions import JunctionMap
from CarlaBEV.src.actors.traffic_light import TrafficLight
from CarlaBEV.src.control.utils import point_to_segment_distance
from CarlaBEV.src.scenes.signals import build_map_traffic_lights


@pytest.fixture(scope="module", autouse=True)
def _headless_pygame():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")


def test_point_to_segment_distance_zero_length_segment():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        dist = point_to_segment_distance(3.0, 4.0, 0.0, 0.0, 0.0, 0.0)
    assert dist == pytest.approx(5.0)


@pytest.mark.parametrize("town", SUPPORTED_MAPS)
def test_junction_map_per_town(town: str):
    jm = JunctionMap.from_canonical_graph(MetricFrame.for_map(town), town_name=town)
    assert len(jm) >= 8
    for zone in jm:
        assert np.isfinite(zone.x_m)
        assert np.isfinite(zone.y_m)
        assert zone.radius_m > 0.0


def test_town07_non_cardinal_signal_roundtrip_and_town01_compat():
    t7_lights = build_map_traffic_lights("Town07")
    non_cardinal = [lt for lt in t7_lights if lt.controls_heading is None]
    assert len(non_cardinal) == 2
    for lt in non_cardinal:
        assert lt.controlled_yaw is not None
        assert np.isfinite(lt.controlled_yaw)
        spec = lt.to_spec()
        assert "controls_yaw" in spec
        rebuilt = TrafficLight.from_spec(spec)
        assert rebuilt.controls_heading is None
        assert rebuilt.controlled_yaw == pytest.approx(lt.controlled_yaw)

    t1_lights = build_map_traffic_lights("Town01")
    assert all("controls_yaw" not in lt.to_spec() for lt in t1_lights)


_CLEAN_RASTER_TOWNS = frozenset({"Town01", "Town02", "Town10HD"})


@pytest.mark.parametrize("town", SUPPORTED_MAPS)
def test_multi_town_navigation_signals_and_autopilot(town: str):
    cfg = EnvConfig(
        map_name=town,
        size=128,
        obs_mode="bev_semantic",
        semantic_mask_ch="7-class",
        action_profile_id="discrete30_v1",
        signals_enabled=True,
        max_episode_duration_s=120.0,
        render_mode="rgb_array",
    )
    env = CarlaBEV(cfg)
    policy = Autopilot(AutopilotConfig(use_signals=True))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for seed in range(2):
                obs, info = env.reset(
                    seed=seed,
                    options=build_random_navigation_options(
                        RandomNavigationReset(
                            difficulty_preset_id="no_traffic", scene_seed=seed
                        )
                    ),
                )
                assert obs.shape == (128, 128, 3)
                assert env.semantic_ids.shape == (128, 128)
                assert info["scene_descriptor"]["scene"] == "rdm"
                policy.reset(env)
                done = False
                while not done:
                    obs, _, term, trunc, info = env.step(policy.act(env))
                    done = term or trunc
                ep = info["episode_info"]
                assert ep["spawned_num_vehicles"] == 0
                assert ep["red_light_violations"] == 0
                if town in _CLEAN_RASTER_TOWNS:
                    assert ep["termination"] == "success", (
                        town,
                        seed,
                        ep["termination"],
                    )
                else:
                    # Town05/Town07 currently contain overhead gantry / bridge-shadow
                    # pixels in the survey rasters; tighten to == "success" once clean
                    # 64-1024 rasters are imported.
                    assert ep["termination"] in {"success", "collision"}

            # Traffic + signals smoke episode
            obs, info = env.reset(
                seed=0,
                options=build_random_navigation_options(
                    RandomNavigationReset(difficulty_preset_id="medium", scene_seed=0)
                ),
            )
            policy.reset(env)
            done = False
            while not done:
                obs, _, term, trunc, info = env.step(policy.act(env))
                done = term or trunc
            ep = info["episode_info"]
            assert ep["spawned_num_signals"] >= 15
            assert ep["spawned_num_vehicles"] > 0
            assert ep["red_light_violations"] == 0
    finally:
        env.close()


@pytest.mark.parametrize("town", SUPPORTED_MAPS)
def test_multi_town_scene_library_strict_replay(town: str, tmp_path):
    db_path = str(tmp_path / f"{town.lower()}_replay.db")
    base_kwargs = dict(
        map_name=town,
        size=128,
        obs_mode="bev_semantic",
        semantic_mask_ch="7-class",
        action_profile_id="discrete30_v1",
        signals_enabled=True,
        scene_library_enabled=True,
        scene_library_path=db_path,
        render_mode="rgb_array",
    )
    opts = build_random_navigation_options(
        RandomNavigationReset(difficulty_preset_id="easy", scene_seed=7)
    )

    env_miss = CarlaBEV(EnvConfig(**base_kwargs))
    pol_miss = Autopilot(AutopilotConfig(use_signals=True))
    miss_obs = []
    miss_rewards = []
    try:
        o, info = env_miss.reset(seed=7, options=opts)
        assert info["scene_cache"]["hit"] is False
        pol_miss.reset(env_miss)
        miss_obs.append(o.copy())
        for _ in range(15):
            o, r, term, trunc, _ = env_miss.step(pol_miss.act(env_miss))
            miss_obs.append(o.copy())
            miss_rewards.append(float(r))
            if term or trunc:
                break
    finally:
        env_miss.close()

    env_hit = CarlaBEV(
        EnvConfig(
            **base_kwargs,
            scene_library_read_only=True,
            scene_library_require_hit=True,
        )
    )
    pol_hit = Autopilot(AutopilotConfig(use_signals=True))
    try:
        o, info = env_hit.reset(seed=7, options=opts)
        assert info["scene_cache"]["hit"] is True
        pol_hit.reset(env_hit)
        assert np.array_equal(o, miss_obs[0])
        for step_idx in range(len(miss_rewards)):
            o, r, term, trunc, _ = env_hit.step(pol_hit.act(env_hit))
            assert np.array_equal(o, miss_obs[step_idx + 1])
            assert float(r) == pytest.approx(miss_rewards[step_idx], abs=0.0)
            if term or trunc:
                break
    finally:
        env_hit.close()
