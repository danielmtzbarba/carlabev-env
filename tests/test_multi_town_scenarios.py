"""Stage 3 multi-town tests: corridors, jaywalk, lead_brake, and red_light_runner."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from CarlaBEV.config import (
    EnvConfig,
    ScenarioConfigReset,
    build_scenario_config_options,
)
from CarlaBEV.envs import CarlaBEV
from CarlaBEV.envs.geometry import SUPPORTED_MAPS
from CarlaBEV.policies import Autopilot, AutopilotConfig
from CarlaBEV.src.scenes.scenarios.corridors import find_straight_corridors
from CarlaBEV.src.scenes.scenarios.jaywalk import JaywalkScenario
from CarlaBEV.src.scenes.scenarios.lead_brake import LeadBrakeScenario
from CarlaBEV.src.scenes.scenarios.red_light_running import RedLightRunningScenario


@pytest.fixture(scope="module", autouse=True)
def _headless_pygame():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")


@pytest.mark.parametrize("town", SUPPORTED_MAPS)
def test_straight_corridors_discovered_per_town(town: str):
    corridors = find_straight_corridors(town, min_length_m=100.0)
    assert len(corridors) >= 10
    assert any(c.has_left_lane for c in corridors)
    assert all(c.length_m >= 100.0 for c in corridors)
    # Deterministic across repeated calls
    assert corridors == find_straight_corridors(town, min_length_m=100.0)


@pytest.mark.parametrize("town", SUPPORTED_MAPS)
def test_red_light_runner_templates_per_town(town: str):
    rlr = RedLightRunningScenario(map_size=128, map_name=town)
    templates = rlr._junction_templates()
    assert len(templates) >= 3


def test_explicit_anchor_preserves_northbound_orientation():
    jw = JaywalkScenario(map_size=128, map_name="Town01")
    jw_actors, _ = jw.sample(
        level=1, anchor=(6820.0, 7600.0), np_rng=np.random.default_rng(0)
    )
    assert jw.last_loaded_context["heading_rad"] == pytest.approx(-math.pi / 2.0)
    assert jw.last_loaded_context["corridor_id"] is None
    ego_rx, ego_ry, _, _ = jw_actors["agent"]
    assert np.allclose(ego_rx, ego_rx[0])
    assert ego_ry[-1] < ego_ry[0]

    lb = LeadBrakeScenario(map_size=128, map_name="Town01")
    lb_actors, _ = lb.sample(
        level=2, anchor=(6820.0, 7600.0), np_rng=np.random.default_rng(0)
    )
    assert lb.last_loaded_context["heading_rad"] == pytest.approx(-math.pi / 2.0)
    assert lb.last_loaded_context["corridor_id"] is None
    ego_rx, ego_ry, _, _ = lb_actors["agent"]
    assert np.allclose(ego_rx, ego_rx[0])
    assert ego_ry[-1] < ego_ry[0]


def _rollout_hazard_trace(
    env: CarlaBEV, opts: dict, seed: int, action: np.ndarray, steps: int = 35
):
    env.reset(seed=seed, options=opts)
    trace = []
    for _ in range(steps):
        _, _, term, trunc, _ = env.step(action)
        actors = env.map.scene.actor_manager.actors
        hazards = [
            a
            for a in (actors.get("vehicle", []) + actors.get("pedestrian", []))
            if getattr(a, "traffic_role", None) == "hazard"
        ]
        assert hazards, "Expected a hazard actor in scenario"
        h = hazards[0]
        trace.append((round(float(h.state[0]), 5), round(float(h.state[1]), 5)))
        if term or trunc:
            break
    return trace


@pytest.mark.parametrize("town", SUPPORTED_MAPS)
@pytest.mark.parametrize(
    ("family", "level"),
    [("jaywalk", 1), ("lead_brake", 2), ("red_light_runner", 1)],
)
def test_multi_town_scenario_non_reactive_and_reactive_control(
    town: str, family: str, level: int
):
    cfg = EnvConfig(
        map_name=town,
        size=128,
        obs_mode="bev_semantic",
        semantic_mask_ch="7-class",
        action_mode="continuous",
        action_profile_id="continuous_gsb_v1",
        max_episode_duration_s=20.0,
        render_mode="rgb_array",
    )
    env = CarlaBEV(cfg)
    brake = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    gas = np.array([0.8, 0.0, 0.0], dtype=np.float32)
    try:
        # Non-reactive: hazard trajectory is identical regardless of ego action.
        nr_opts = build_scenario_config_options(
            ScenarioConfigReset(
                scenario_id=family, level=level, trigger_mode="non_reactive"
            )
        )
        t_brake = _rollout_hazard_trace(env, nr_opts, seed=0, action=brake, steps=30)
        t_gas = _rollout_hazard_trace(env, nr_opts, seed=0, action=gas, steps=30)
        common = min(len(t_brake), len(t_gas))
        assert common >= 10
        assert t_brake[:common] == t_gas[:common]

        # Reactive: hazard trajectory diverges between full brake and cruise.
        re_opts = build_scenario_config_options(
            ScenarioConfigReset(
                scenario_id=family, level=level, trigger_mode="reactive"
            )
        )
        t_brake_r = _rollout_hazard_trace(env, re_opts, seed=0, action=brake, steps=45)
        t_gas_r = _rollout_hazard_trace(env, re_opts, seed=0, action=gas, steps=45)
        common_r = min(len(t_brake_r), len(t_gas_r))
        assert common_r >= 10
        assert t_brake_r[:common_r] != t_gas_r[:common_r]
    finally:
        env.close()


@pytest.mark.parametrize("town", SUPPORTED_MAPS)
def test_multi_town_scenario_firing_and_high_levels(town: str):
    cfg = EnvConfig(
        map_name=town,
        size=128,
        obs_mode="bev_semantic",
        semantic_mask_ch="7-class",
        action_mode="continuous",
        action_profile_id="continuous_gsb_v1",
        max_episode_duration_s=20.0,
        render_mode="rgb_array",
    )
    env = CarlaBEV(cfg)
    pol = Autopilot(AutopilotConfig(use_signals=False))
    try:
        # Smoke test highest levels (jaywalk L4 with rear vehicle, lead_brake L3 with left+rear)
        for family, level in (("jaywalk", 4), ("lead_brake", 3)):
            opts = build_scenario_config_options(
                ScenarioConfigReset(
                    scenario_id=family, level=level, trigger_mode="reactive"
                )
            )
            env.reset(seed=1, options=opts)
            vehs = env.map.scene.actor_manager.actors.get("vehicle", [])
            assert len(vehs) >= (1 if family == "jaywalk" else 3)

        # Firing check across all 3 families in reactive mode
        fired_total = 0
        total_runs = 0
        for family, level in (
            ("jaywalk", 1),
            ("lead_brake", 1),
            ("red_light_runner", 1),
        ):
            for seed in range(2):
                opts = build_scenario_config_options(
                    ScenarioConfigReset(
                        scenario_id=family, level=level, trigger_mode="reactive"
                    )
                )
                env.reset(seed=seed, options=opts)
                pol.reset(env)
                done = False
                info = {}
                while not done:
                    ap = pol.act(env)
                    v = float(
                        getattr(env.map.hero, "v_mps", getattr(env.map.hero, "v", 0.0))
                    )
                    gas = 0.7 if v < 10.0 else 0.0
                    _, _, term, trunc, info = env.step(
                        np.array([gas, float(ap[1]), 0.0], dtype=np.float32)
                    )
                    done = term or trunc
                total_runs += 1
                if (info.get("episode_info", {}).get("hazard") or {}).get("fired"):
                    fired_total += 1
        assert fired_total >= total_runs - 1, (town, fired_total, total_runs)
    finally:
        env.close()
