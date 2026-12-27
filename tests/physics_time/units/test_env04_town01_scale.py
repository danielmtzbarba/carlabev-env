"""ENV-04: Town01 0.5 m/px metric scale, old-scale rejection, pedestrian visibility & scenarios."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from CarlaBEV.config import EnvConfig, RunConfig
from CarlaBEV.envs import make_env
from CarlaBEV.envs.carlabev import CarlaBEV
from CarlaBEV.envs.fov import FovRenderer, FovRenderSpec
from CarlaBEV.envs.geometry import (
    MAP_VISIBLE_METERS,
    SUPPORTED_SURFACE_SIZES,
    MetricFrame,
)
from CarlaBEV.envs.transforms import SurfaceFrame
from CarlaBEV.envs.utils import asset_path
from CarlaBEV.envs.world_renderer import WorldRenderer, surface_ids
from CarlaBEV.scenarios import list_authored_scene_paths
from CarlaBEV.semantics import SemanticClass
from CarlaBEV.src.geometry.body import Body, Footprint
from CarlaBEV.src.managers.scene_library import (
    deserialize_scene_payload,
    serialize_scene_payload,
)
from CarlaBEV.wrappers.rgb_to_semantic import (
    enforce_pedestrian_min_size,
    ids_to_semantic_mask,
    resize_semantic_mask,
)

REPO = Path(__file__).resolve().parents[3]


def test_town01_lane_width_and_road_grid_match_carla_within_two_percent():
    assert MAP_VISIBLE_METERS["Town01"] == 64.0
    frame = MetricFrame.for_map("Town01", 128)
    assert math.isclose(frame.meters_per_pixel, 0.5, rel_tol=1e-12)

    sem128 = np.array(
        Image.open(Path(asset_path) / "Town01" / "Town01-128-sem.png").convert("L")
    )
    driv = sem128 == 127
    # Straight two-lane roads across Town01 are 16 px = 8.0 m (two 4.0 m lanes).
    widths_m = []
    for y in (450, 700, 950):
        diff = np.diff(np.concatenate(([0], driv[y].astype(int), [0])))
        starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
        widths_m.extend(
            (e - s) * frame.meters_per_pixel
            for s, e in zip(starts, ends)
            if 8 <= (e - s) <= 24
        )
    assert widths_m and all(abs(w - 8.0) / 8.0 <= 0.02 for w in widths_m), widths_m

    # Canonical vehicle road graph matches CARLA Town01 (~398 x 332 m) within 2%.
    from CarlaBEV.src.planning.town01_canonical_graph import (
        load_canonical_vehicle_graph,
    )

    graph = load_canonical_vehicle_graph("Town01")
    pts_m = np.array(
        [frame.raw_to_meters(d["pos_raw"]) for _, d in graph.nodes(data=True)],
        dtype=float,
    )
    span_x = float(pts_m[:, 0].max() - pts_m[:, 0].min())
    span_y = float(pts_m[:, 1].max() - pts_m[:, 1].min())
    assert abs(span_y - 398.0) / 398.0 <= 0.02, span_y
    assert abs(span_x - 332.0) / 332.0 <= 0.02, span_x


@pytest.mark.parametrize("size", SUPPORTED_SURFACE_SIZES)
def test_pixel_meter_round_trips_at_every_supported_size(size):
    frame = MetricFrame.for_map("Town01", size)
    assert math.isclose(frame.visible_meters, 64.0)
    assert math.isclose(frame.meters_per_pixel, 64.0 / size)
    for pt in ((0.0, 0.0), (17.25, 93.5), (size * 0.75, size * 0.25)):
        assert np.allclose(frame.meters_to_surface(frame.surface_to_meters(pt)), pt)
        assert np.allclose(frame.raw_to_surface(frame.surface_to_raw(pt)), pt)
        assert np.allclose(
            frame.meters_to_raw(frame.raw_to_meters(frame.surface_to_raw(pt))),
            frame.surface_to_raw(pt),
        )


def test_no_remaining_03125_or_40m_scale_literals_in_runtime():
    pattern = re.compile(r"\b0\.3125\b|40\.0\s*/\s*128")
    offenders = []
    for root in ("CarlaBEV/src", "CarlaBEV/envs", "CarlaBEV/config"):
        for path in (REPO / root).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if pattern.search(text):
                offenders.append(str(path.relative_to(REPO)))
    assert not offenders, f"old-scale literals remain in runtime: {offenders}"


def test_old_scale_authored_scene_and_payload_fail_loudly(tmp_path):
    path = next(p for p in list_authored_scene_paths() if "jaywalk-01.01" in str(p))
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    old_file = tmp_path / "old_40m.json"
    old_data = {
        **data,
        "frame": {"kind": "surface", "size": 128, "visible_meters": 40.0},
    }
    old_file.write_text(json.dumps(old_data), encoding="utf-8")

    untagged_file = tmp_path / "untagged.json"
    untagged_data = {k: v for k, v in data.items() if k != "frame"}
    untagged_file.write_text(json.dumps(untagged_data), encoding="utf-8")

    env = CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            obs_mode="bev_rgb",
            scene_library_enabled=False,
        )
    )
    try:
        for bad in (old_file, untagged_file):
            with pytest.raises(ValueError, match="metric scale mismatch"):
                env.reset(
                    seed=0,
                    options={"scene": "jaywalk", "config_file": str(bad)},
                )
        env.reset(seed=0, options={"scene": "jaywalk", "level": 1})
        actors = {
            "agent": (list(env.map.hero.cx), list(env.map.hero.cy), 8.0, 8.0),
            "vehicle": [],
            "pedestrian": [],
            "target": [],
            "traffic_light": [],
        }
        payload = serialize_scene_payload(actors, surface_size=128, visible_meters=64.0)
        old_payload = {
            **payload,
            "frame": {"kind": "surface", "size": 128, "visible_meters": 40.0},
        }
        with pytest.raises(ValueError, match="metric scale mismatch"):
            deserialize_scene_payload(old_payload, map_size=128, units=env.units)
    finally:
        env.close()


def test_pedestrian_pixels_survive_at_128_and_priority_96():
    metric = MetricFrame.for_map("Town01", 128)
    static_ids = np.full((256, 256), int(SemanticClass.DRIVABLE), dtype=np.uint8)
    padding = 128
    frame = SurfaceFrame(
        pixels_per_world=1.0, origin=(padding, padding), y_axis_down=True
    )
    world_renderer = WorldRenderer(
        static_ids, padding=padding, metric=metric, frame=frame
    )
    fov = FovRenderer(FovRenderSpec(output_size=128, mask_fov=False))
    ped_fp = Footprint.circle(0.3, name="pedestrian")

    ego_x_m, ego_y_m = 64.0, 64.0
    ego_px = world_renderer._to_px(ego_x_m, ego_y_m)

    headings = np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False)
    offsets = [(5.0, 0.0), (10.3, 2.1), (15.7, -4.4), (8.2, 6.3), (-4.5, 9.1)]
    for yaw in headings:
        for dx, dy in offsets:
            world_renderer.begin_frame()
            world_renderer.draw_body(
                Body(ped_fp, ego_x_m + dx, ego_y_m + dy, 0.0, 0.0),
                int(SemanticClass.PEDESTRIAN),
            )
            crop = fov.extract_crop(
                world_renderer.world, fov.compute_crop_rect(ego_px, world_renderer.size)
            )
            rot, rot_rect = fov.rotate_crop(crop, yaw)
            out = fov.compose_output(rot, rot_rect)
            ids128 = surface_ids(out)
            m128 = ids_to_semantic_mask(ids128, mode="6-class")
            m96 = resize_semantic_mask(m128, (96, 96), mode="6-class")
            assert m128[4].sum() >= 1.0
            assert m96[4].sum() >= 1.0


def test_pedestrian_min_obs_px_is_opt_in_and_preserves_collision_geometry():
    # Default config is native 128x128 with opt-in dilation off.
    cfg = EnvConfig(render_mode="rgb_array")
    assert cfg.obs_size == (128, 128)
    assert cfg.pedestrian_min_obs_px == 0

    # Standalone semantic BEV test (e.g. predicted/perceived grid with a 1-px pedestrian).
    grid = np.zeros((6, 64, 64), dtype=np.float32)
    grid[4, 20, 30] = 1.0
    unchanged = enforce_pedestrian_min_size(grid, mode="6-class", min_px=0)
    assert unchanged[4].sum() == 1.0
    dilated = enforce_pedestrian_min_size(grid, mode="6-class", min_px=4)
    assert dilated[4].sum() == 16.0
    assert grid[4].sum() == 1.0  # input not mutated

    # End-to-end env test: dilation enlarges observation pixels only, not physical footprint.
    opts = {
        "scene": "jaywalk",
        "level": 1,
        "ego_speed": 10.0,
        "cross_delay": 0.5,
        "cross_offset": 0.0,
    }
    e_off = make_env(
        RunConfig(
            env=EnvConfig(
                render_mode="rgb_array",
                obs_mode="bev_semantic",
                semantic_mask_ch="6-class",
                frame_stack=1,
                scene_library_enabled=False,
                pedestrian_min_obs_px=0,
            ),
            num_envs=1,
        )
    )
    e_on = make_env(
        RunConfig(
            env=EnvConfig(
                render_mode="rgb_array",
                obs_mode="bev_semantic",
                semantic_mask_ch="6-class",
                frame_stack=1,
                scene_library_enabled=False,
                pedestrian_min_obs_px=5,
            ),
            num_envs=1,
        )
    )
    try:
        obs_off, _ = e_off.reset(seed=3, options=opts)
        obs_on, _ = e_on.reset(seed=3, options=opts)
        assert obs_off.shape == (1, 6, 128, 128)
        assert obs_on.shape == (1, 6, 128, 128)
        assert obs_off[0, 4].sum() >= 1.0
        assert obs_on[0, 4].sum() >= 25.0
        ped_off = e_off.envs[0].unwrapped.map.actor_manager.actors["pedestrian"][0]
        ped_on = e_on.envs[0].unwrapped.map.actor_manager.actors["pedestrian"][0]
        assert ped_off.footprint == ped_on.footprint
        assert math.isclose(ped_off.footprint.radius_m, 0.3)
    finally:
        e_off.close()
        e_on.close()


def test_scripted_scenarios_reach_critical_interaction_at_calibrated_scale():
    env = CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            obs_mode="bev_rgb",
            action_mode="continuous",
            scene_library_enabled=False,
        )
    )
    try:
        # 1. Jaywalk: pedestrian crosses into ego's lane before ego reaches the goal.
        env.reset(
            seed=3,
            options={
                "scene": "jaywalk",
                "level": 1,
                "ego_speed": 10.0,
                "cross_delay": 1.0,
                "cross_offset": 0.0,
            },
        )
        ped = env.map.actor_manager.actors["pedestrian"][0]
        entered = False
        for _ in range(50):
            _, _, term, trunc, _ = env.step(np.array([0.0, 0.0, 1.0], dtype=np.float32))
            if ped.behavior_state in ("entering", "crossing"):
                entered = True
                break
            if term or trunc:
                break
        assert entered and env.len_ego_route >= 70.0

        # 2. Lead brake: lead car actually brakes before ego reaches the goal.
        env.reset(
            seed=3,
            options={
                "scene": "lead_brake",
                "level": 2,
                "ego_speed": 10.0,
                "lead_speed": 10.0,
                "lead_gap": 12.0,
                "brake_delay": 2.5,
                "brake_strength": 4.0,
            },
        )
        lead = env.map.actor_manager.actors["vehicle"][0]
        braked = False
        for _ in range(45):
            _, _, term, trunc, _ = env.step(np.array([0.0, 0.0, 1.0], dtype=np.float32))
            if getattr(lead.behavior, "braking", False):
                braked = True
                break
            if term or trunc:
                break
        assert braked and env.len_ego_route >= 85.0

        # 3. Red-light runner: adversary enters/crosses intersection on red.
        env.reset(
            seed=3,
            options={
                "scene": "red_light_runner",
                "level": 1,
                "ego_speed": 10.0,
                "adv_speed": 14.0,
                "junction_id": "332",
                "launch_delay": 0.0,
            },
        )
        adv = env.map.actor_manager.actors["vehicle"][0]
        red = next(
            t
            for t in env.map.actor_manager.actors["traffic_light"]
            if t.state_name == "red"
        )
        line_x = red.stop_line_m()[0]
        assert adv._controller.x_m < line_x
        crossed = False
        for _ in range(60):
            _, _, term, trunc, _ = env.step(np.array([0.0, 0.0, 1.0], dtype=np.float32))
            if adv._controller.x_m > line_x + 2.0:
                crossed = True
                break
            if term or trunc:
                break
        assert crossed
    finally:
        env.close()
