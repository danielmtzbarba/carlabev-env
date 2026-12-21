"""Tests for structured episode metrics, Pydantic contracts, and the mean_ttc fix (ENV-01)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from pydantic import ValidationError

from CarlaBEV.config import EnvConfig, RunConfig
from CarlaBEV.contracts import (
    METRICS_SCHEMA_VERSION,
    EpisodeMetricsInfo,
    StepMetricsInfo,
    public_info,
)
from CarlaBEV.envs import CarlaBEV, make_env
from CarlaBEV.src.deeprl.route_progress import RoutePolyline
from CarlaBEV.src.deeprl.stats import EpisodeStats, Stats


SNAPSHOT_PATH = Path(__file__).parent / "snapshots" / "metrics_schema_v1.json"


def _synthetic_info(
    *,
    x: float,
    y: float,
    yaw: float = 0.0,
    speed: float = 5.0,
    prev_x: float | None = None,
    prev_y: float | None = None,
    step_index: int = 1,
    dt: float = 0.1,
    min_ttc_s: float | None = math.inf,
    min_ttc_npc_id: str | None = None,
    collided: str | None = None,
    npc_id: str | None = None,
    classification: str | None = None,
    map_blocking: bool = False,
    map_offroad: bool = False,
    red_light_violations: int = 0,
    dist2wp_m: float = 0.0,
    accel_long: float = 0.0,
    accel_lat: float = 0.0,
    jerk_long: float = 0.0,
    jerk_lat: float = 0.0,
    yaw_rate_deg: float = 0.0,
    yaw_acc_deg: float = 0.0,
    reward: float = 0.0,
    cause: str | None = None,
) -> dict:
    last_state = [
        x if prev_x is None else prev_x,
        y if prev_y is None else prev_y,
        yaw,
        speed,
    ]
    return {
        "hero": {
            "state_m": [x, y, yaw, speed],
            "last_state_m": last_state,
            "speed_mps": speed,
            "sim_time_s": step_index * dt,
            "step_index": step_index,
            "physics_dt_s": dt,
            "dist2wp_m": dist2wp_m,
            "accel_long": accel_long,
            "accel_lat": accel_lat,
            "jerk_long": jerk_long,
            "jerk_lat": jerk_lat,
            "yaw_rate": yaw_rate_deg,
            "yaw_acc": yaw_acc_deg,
        },
        "scene": {
            "sim_time_s": step_index * dt,
            "step_index": step_index,
            "physics_dt_s": dt,
            "route_length": 100.0,
            "dist2goal_m": max(0.0, 100.0 - x),
        },
        "collision": {
            "collided": collided,
            "npc_id": npc_id,
            "classification": classification,
            "min_ttc_s": min_ttc_s,
            "min_ttc_npc_id": min_ttc_npc_id,
            "map_blocking": map_blocking,
            "map_offroad": map_offroad,
        },
        "signals": {
            "red_light_violations": red_light_violations,
        },
        "reward": {
            "reward": reward,
            "cause": cause,
        },
    }


def _env_cfg(**overrides) -> EnvConfig:
    defaults = dict(
        render_mode="rgb_array",
        scene_library_enabled=False,
    )
    defaults.update(overrides)
    return EnvConfig(**defaults)


# ---------------------------------------------------------------------------
# 1. Schema snapshot & config validation
# ---------------------------------------------------------------------------


def test_metrics_schema_v1_matches_committed_snapshot():
    expected = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    actual = {
        "StepMetricsInfo": StepMetricsInfo.model_json_schema(),
        "EpisodeMetricsInfo": EpisodeMetricsInfo.model_json_schema(),
    }
    assert actual == expected


def test_env_config_validates_metrics_fields():
    cfg = _env_cfg(
        metrics_trace=True,
        metrics_ttc_thresholds_s=(0.5, 1.5, 3.0),
        metrics_route_deviation_m=12.0,
    )
    assert cfg.metrics_trace is True
    assert cfg.metrics_ttc_thresholds_s == (0.5, 1.5, 3.0)
    assert cfg.metrics_route_deviation_m == 12.0

    with pytest.raises(ValidationError):
        _env_cfg(metrics_ttc_thresholds_s=(0.0, 1.0))
    with pytest.raises(ValidationError):
        _env_cfg(metrics_ttc_thresholds_s=(float("inf"),))
    with pytest.raises(ValidationError):
        _env_cfg(metrics_route_deviation_m=0.0)


def test_public_info_validates_metrics_and_strips_nested_nones():
    ep = EpisodeStats(route_polyline=RoutePolyline([(0.0, 0.0), (100.0, 0.0)]))
    ep.step(_synthetic_info(x=5.0, y=0.0, min_ttc_s=math.inf))
    raw = {
        "metrics": ep.step_metrics(),
        "episode_info": {
            "mean_ttc": ep.mean_ttc,
            "metrics": ep.build_episode_metrics(
                termination="max_actions", truncated=True, duration_s=0.1
            ),
        },
    }
    cleaned = public_info(raw)
    assert "min_ttc_s" not in cleaned["metrics"]
    assert "mean_ttc" not in cleaned["episode_info"]
    assert "min_ttc_s" not in cleaned["episode_info"]["metrics"]["ttc"]
    assert "trace" not in cleaned["episode_info"]["metrics"]
    assert cleaned["episode_info"]["metrics"]["metrics_schema_version"] == (
        METRICS_SCHEMA_VERSION
    )

    bad = dict(cleaned)
    bad["metrics"] = {**cleaned["metrics"], "unexpected": 1}
    with pytest.raises(ValidationError):
        public_info(bad)


# ---------------------------------------------------------------------------
# 2. Unit tests: TTC aggregation, infractions, comfort SI, rolling rates
# ---------------------------------------------------------------------------


def test_ttc_finite_inf_missing_and_terminal_step():
    # All inf -> mean_ttc is None, min_ttc_s omitted (never silent 0.0).
    ep_inf = EpisodeStats()
    ep_inf.step(_synthetic_info(x=1.0, y=0.0, step_index=1, min_ttc_s=math.inf))
    ep_inf.step(_synthetic_info(x=2.0, y=0.0, step_index=2, min_ttc_s=None))
    assert ep_inf.mean_ttc is None
    m_inf = ep_inf.build_episode_metrics(
        termination="max_actions", truncated=True, duration_s=0.2
    )
    assert "min_ttc_s" not in m_inf["ttc"]
    assert m_inf["ttc"]["time_below_ttc_s"] == {"1.0": 0.0, "2.0": 0.0}

    # Mixed inf + finite + terminal-step 0.0 collision TTC.
    ep = EpisodeStats(ttc_thresholds_s=(1.0, 2.0))
    ep.step(_synthetic_info(x=1.0, y=0.0, step_index=1, min_ttc_s=math.inf))
    ep.step(
        _synthetic_info(
            x=2.0, y=0.0, step_index=2, min_ttc_s=1.5, min_ttc_npc_id="veh_3"
        )
    )
    ep.step(
        _synthetic_info(
            x=3.0, y=0.0, step_index=3, min_ttc_s=0.5, min_ttc_npc_id="veh_3"
        )
    )
    ep.step(
        _synthetic_info(
            x=4.0,
            y=0.0,
            step_index=4,
            min_ttc_s=0.0,
            min_ttc_npc_id="veh_3",
            collided="vehicle",
            npc_id="veh_3",
            classification="rear_end",
            cause="collision",
        )
    )
    assert ep.mean_ttc == pytest.approx((1.5 + 0.5 + 0.0) / 3.0)
    m = ep.build_episode_metrics(
        termination="collision", truncated=False, duration_s=0.4
    )
    EpisodeMetricsInfo.model_validate(m)
    assert m["ttc"]["min_ttc_s"] == pytest.approx(0.0)
    assert m["ttc"]["min_ttc_t_s"] == pytest.approx(0.4)
    assert m["ttc"]["min_ttc_npc_id"] == "veh_3"
    assert m["ttc"]["time_below_ttc_s"]["1.0"] == pytest.approx(0.2)
    assert m["ttc"]["time_below_ttc_s"]["2.0"] == pytest.approx(0.3)


def test_infraction_events_recorded_per_type_and_odometer_offroad():
    ep = EpisodeStats(
        route_polyline=RoutePolyline([(0.0, 0.0), (50.0, 0.0)]),
        initial_pos_m=(0.0, 0.0),
        offroad_terminate_after_s=0.2,
        route_deviation_threshold_m=15.0,
    )
    ep.step(
        _synthetic_info(
            x=2.0,
            y=0.0,
            step_index=1,
            collided="pedestrian",
            npc_id="ped_0",
            classification="pedestrian",
            speed=6.0,
        )
    )
    ep.step(
        _synthetic_info(
            x=4.0,
            y=0.0,
            step_index=2,
            collided="vehicle",
            npc_id="veh_1",
            classification="rear_end",
            speed=7.0,
        )
    )
    ep.step(_synthetic_info(x=6.0, y=0.0, step_index=3, map_blocking=True, speed=4.0))
    ep.step(
        _synthetic_info(x=8.0, y=0.0, step_index=4, red_light_violations=1, speed=8.0)
    )
    ep.step(_synthetic_info(x=10.0, y=16.0, step_index=5, dist2wp_m=16.0, speed=5.0))
    ep.step(_synthetic_info(x=12.0, y=16.0, step_index=6, map_offroad=True, speed=5.0))
    ep.step(_synthetic_info(x=14.0, y=16.0, step_index=7, map_offroad=True, speed=5.0))

    m = ep.build_episode_metrics(
        termination="off_road", truncated=False, duration_s=0.7
    )
    EpisodeMetricsInfo.model_validate(m)
    types = [ev["type"] for ev in m["infractions"]]
    assert types == [
        "collision_pedestrian",
        "collision_vehicle",
        "collision_layout",
        "red_light",
        "route_deviation",
        "offroad_termination",
    ]
    assert m["infractions"][0]["npc_id"] == "ped_0"
    assert m["infractions"][0]["classification"] == "pedestrian"
    assert m["infractions"][1]["npc_id"] == "veh_1"
    assert m["infractions"][1]["classification"] == "rear_end"
    assert m["infractions"][3]["t_s"] == pytest.approx(0.4)
    assert m["infractions"][3]["ego_speed_mps"] == pytest.approx(8.0)
    assert m["progress"]["distance_offroad_m"] == pytest.approx(4.0)


def test_comfort_extrema_in_si_units_and_optional_trace():
    ep = EpisodeStats(metrics_trace=True)
    ep.step(
        _synthetic_info(
            x=1.0,
            y=0.0,
            yaw=0.2,
            speed=5.0,
            step_index=1,
            accel_long=-3.5,
            accel_lat=2.0,
            jerk_long=3.0,
            jerk_lat=4.0,
            yaw_rate_deg=90.0,
            yaw_acc_deg=-180.0,
        )
    )
    ep.step(
        _synthetic_info(
            x=2.0,
            y=0.0,
            yaw=0.4,
            speed=4.5,
            step_index=2,
            accel_long=-1.0,
            accel_lat=-2.5,
            jerk_long=1.0,
            jerk_lat=0.0,
            yaw_rate_deg=-45.0,
            yaw_acc_deg=90.0,
        )
    )
    m = ep.build_episode_metrics(
        termination="max_actions", truncated=True, duration_s=0.2
    )
    EpisodeMetricsInfo.model_validate(m)
    comfort = m["comfort"]
    assert comfort["lon_accel_min"] == pytest.approx(-3.5)
    assert comfort["lon_accel_max"] == pytest.approx(-1.0)
    assert comfort["abs_lat_accel_max"] == pytest.approx(2.5)
    assert comfort["abs_yaw_rate_max"] == pytest.approx(math.pi / 2.0)
    assert comfort["abs_yaw_accel_max"] == pytest.approx(math.pi)
    assert comfort["abs_lon_jerk_max"] == pytest.approx(3.0)
    assert comfort["abs_jerk_mag_max"] == pytest.approx(5.0)
    assert len(m["trace"]["t_s"]) == 2
    assert m["trace"]["yaw_rate_rad_s"][0] == pytest.approx(math.pi / 2.0)


def test_rolling_rates_include_current_episode_and_unfinished_counts_timeouts():
    stats = Stats()
    stats.step(_synthetic_info(x=1.0, y=0.0, cause="success"))
    s1 = stats.terminated(termination="success", truncated=False, duration_s=0.1)
    assert s1["success_rate"] == pytest.approx(1.0)
    assert s1["unfinished_rate"] == pytest.approx(0.0)

    stats.step(_synthetic_info(x=1.0, y=0.0, cause="max_actions"))
    s2 = stats.terminated(termination="max_actions", truncated=True, duration_s=0.1)
    assert s2["success_rate"] == pytest.approx(0.5)
    assert s2["collision_rate"] == pytest.approx(0.0)
    assert s2["unfinished_rate"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 3. Physics, reward independence, scenarios, replay & vector collation
# ---------------------------------------------------------------------------


def test_constant_radius_turn_yaw_rate_in_rad_per_s():
    env = CarlaBEV(
        _env_cfg(
            action_mode="continuous",
            action_profile_id="continuous_gsb_v1",
            ego_steer_response_tau_s=0.0,
            max_episode_duration_s=1.0,
            metrics_trace=True,
        )
    )
    try:
        env.reset(
            seed=0,
            options={
                "scene": "lead_brake",
                "level": 1,
                "ego_speed": 6.0,
                "lead_gap": 40.0,
            },
        )
        # Hold steady steer with zero throttle/brake, measure yaw_rate vs v * tan(delta) / L.
        wheelbase = env.units.ego.wheelbase_m
        errors = []
        for _ in range(5):
            _, _, terminated, truncated, info = env.step(
                np.array([0.0, 0.5, 0.0], dtype=np.float32)
            )
            v = float(env.map.hero.v_mps)
            delta = float(env.map.hero.delta)
            expected_yaw_rate = abs(v * math.tan(delta) / wheelbase)
            measured_yaw_rate = abs(math.radians(float(info["hero"]["yaw_rate"])))
            if expected_yaw_rate > 1e-3:
                errors.append(
                    abs(measured_yaw_rate - expected_yaw_rate) / expected_yaw_rate
                )
            if terminated or truncated:
                break
        assert errors
        assert max(errors) < 0.02
    finally:
        env.close()


def test_odometer_consistent_across_action_repeat():
    def _run(action_repeat: int) -> dict:
        env = CarlaBEV(
            _env_cfg(
                action_mode="continuous",
                action_profile_id="continuous_gsb_v1",
                physics_dt=0.1,
                action_repeat=action_repeat,
                max_episode_duration_s=1.0,
            )
        )
        try:
            env.reset(
                seed=1,
                options={
                    "scene": "lead_brake",
                    "level": 1,
                    "ego_speed": 6.0,
                    "lead_gap": 40.0,
                },
            )
            action = np.array([0.4, 0.0, 0.0], dtype=np.float32)
            while True:
                _, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    return info["episode_info"]["metrics"]
        finally:
            env.close()

    m1 = _run(1)
    m2 = _run(2)
    assert m1["progress"]["distance_driven_m"] > 5.0
    assert m1["progress"]["distance_driven_m"] == pytest.approx(
        m2["progress"]["distance_driven_m"], rel=1e-9, abs=1e-9
    )
    assert m1["progress"]["route_progress_m"] == pytest.approx(
        m2["progress"]["route_progress_m"], rel=1e-9, abs=1e-9
    )


def test_metrics_are_identical_across_reward_families():
    def _rollout(reward_mode: str, reward_profile_id: str) -> dict:
        env = CarlaBEV(
            _env_cfg(
                reward_mode=reward_mode,
                reward_profile_id=reward_profile_id,
                max_episode_duration_s=1.5,
            )
        )
        try:
            env.reset(seed=1, options={"scene": "lead_brake", "level": 1})
            while True:
                _, _, terminated, truncated, info = env.step(0)
                if terminated or truncated:
                    return info["episode_info"]["metrics"]
        finally:
            env.close()

    m_carl = _rollout("carl", "carl_base_v1")
    m_shaping = _rollout("shaping", "shaping_base_v1")
    for key in ("progress", "ttc", "comfort", "infractions"):
        assert m_carl[key] == m_shaping[key]


@pytest.mark.parametrize("scene", ["lead_brake", "jaywalk", "red_light_runner"])
def test_scenarios_emit_valid_json_serializable_episode_metrics(scene: str):
    env = CarlaBEV(_env_cfg(max_episode_duration_s=5.0))
    try:
        env.reset(seed=1, options={"scene": scene, "level": 1})
        step_finite_ttcs = []
        prev_progress = 0.0
        ep_metrics = None
        for _ in range(80):
            _, _, terminated, truncated, info = env.step(1)  # full gas
            step_m = StepMetricsInfo.model_validate(info["metrics"])
            assert step_m.route_progress_m >= prev_progress - 1e-12
            prev_progress = step_m.route_progress_m
            raw_ttc = info["collision"].get("min_ttc_s")
            if raw_ttc is not None and math.isfinite(raw_ttc):
                step_finite_ttcs.append(float(raw_ttc))
            if terminated or truncated:
                ep_metrics = info["episode_info"]["metrics"]
                break
        assert ep_metrics is not None
        validated = EpisodeMetricsInfo.model_validate(ep_metrics)
        json.dumps(ep_metrics)  # must be strictly JSON serializable
        if step_finite_ttcs:
            assert validated.ttc.min_ttc_s == pytest.approx(min(step_finite_ttcs))
            if validated.outcome.termination == "collision" and any(
                ev.type in ("collision_vehicle", "collision_pedestrian")
                for ev in validated.infractions
            ):
                assert validated.ttc.min_ttc_s == pytest.approx(0.0)
    finally:
        env.close()


def test_goal_success_sets_route_completion_to_one():
    env = CarlaBEV(_env_cfg())
    try:
        env.reset(seed=0, options={"num_vehicles": 0, "route_dist_range": [50, 150]})
        goal = env.map.actor_manager.actors["target"][-1]
        env.map.hero.x, env.map.hero.y = goal.position
        _, _, terminated, truncated, info = env.step(0)
        assert terminated and not truncated
        metrics = EpisodeMetricsInfo.model_validate(info["episode_info"]["metrics"])
        assert metrics.outcome.termination == "success"
        assert metrics.progress.route_completion == pytest.approx(1.0)
        assert metrics.progress.route_progress_m == pytest.approx(
            metrics.progress.route_length_m
        )
    finally:
        env.close()


def test_metrics_identical_on_scene_library_miss_vs_hit(tmp_path: Path):
    db_path = str(tmp_path / "metrics_replay.db")
    options = {"num_vehicles": 8, "route_dist_range": [40, 80]}

    def _run(read_only: bool, require_hit: bool) -> tuple[bool, dict]:
        env = CarlaBEV(
            EnvConfig(
                render_mode="rgb_array",
                max_episode_duration_s=1.5,
                scene_library_enabled=True,
                scene_library_path=db_path,
                scene_library_read_only=read_only,
                scene_library_require_hit=require_hit,
            )
        )
        try:
            _, rinfo = env.reset(seed=7, options=dict(options))
            hit = bool(rinfo["scene_cache"]["hit"])
            while True:
                _, _, terminated, truncated, info = env.step(1)
                if terminated or truncated:
                    return hit, info["episode_info"]["metrics"]
        finally:
            env.close()

    hit1, m_miss = _run(read_only=False, require_hit=False)
    hit2, m_hit = _run(read_only=True, require_hit=True)
    assert hit1 is False
    assert hit2 is True
    assert m_miss == m_hit


@pytest.mark.parametrize(
    "vectorization", [gym.vector.SyncVectorEnv, gym.vector.AsyncVectorEnv]
)
def test_vector_env_collates_sparse_step_and_episode_metrics(vectorization):
    # Env 0 has traffic (finite TTC, early collision or timeout at 0.5s),
    # Env 1 has no traffic (no finite TTC -> min_ttc_s absent, timeout at 0.8s).
    cfgs = [
        _env_cfg(max_episode_duration_s=0.5, metrics_trace=True),
        _env_cfg(max_episode_duration_s=0.8, metrics_trace=True, traffic_enabled=False),
    ]
    envs = vectorization([lambda c=c: CarlaBEV(c) for c in cfgs])
    try:
        envs.reset(seed=[1, 2], options={"scene": "lead_brake", "level": 1})
        # Also test make_env collation with ragged episode terminations.
        done_seen = [False, False]
        for _ in range(12):
            _, _, terminated, truncated, info = envs.step(np.array([1, 0]))
            assert "metrics" in info
            assert info["metrics"]["route_progress_m"].shape == (2,)
            done = np.asarray(terminated) | np.asarray(truncated)
            for idx in range(2):
                if done[idx] and not done_seen[idx]:
                    done_seen[idx] = True
                    ep_m = info["episode_info"]["metrics"]
                    assert ep_m["metrics_schema_version"][idx] == METRICS_SCHEMA_VERSION
                    assert len(ep_m["trace"]["t_s"][idx]) >= 1
            if all(done_seen):
                break
        assert all(done_seen)
    finally:
        envs.close()


def test_make_env_vector_collation_with_sparse_optional_ttc():
    envs = make_env(
        RunConfig(
            num_envs=2,
            env=_env_cfg(max_episode_duration_s=0.5, obs_size=(96, 96)),
        )
    )
    try:
        envs.reset(
            seed=[0, 1], options={"num_vehicles": 0, "route_dist_range": [40, 80]}
        )
        for _ in range(10):
            _, _, terminated, truncated, info = envs.step(np.array([1, 0]))
            assert "metrics" in info
            if (terminated | truncated).all():
                ep_m = info["episode_info"]["metrics"]
                assert ep_m["metrics_schema_version"].tolist() == [1, 1]
                assert "mean_ttc" not in info["episode_info"]
                return
        raise AssertionError("Expected episodes to terminate/truncate")
    finally:
        env_close = getattr(envs, "close", None)
        if env_close is not None:
            env_close()


def test_live_env_infraction_attribution_vehicle_pedestrian_and_layout():
    # 1. Vehicle hit on lead_brake
    env = CarlaBEV(_env_cfg(max_episode_duration_s=6.0))
    try:
        env.reset(
            seed=0,
            options={
                "scene": "lead_brake",
                "level": 1,
                "lead_gap": 6.0,
                "lead_speed": 0.0,
                "brake_delay": 50.0,
                "ego_speed": 10.0,
            },
        )
        m_veh = None
        for _ in range(40):
            _, _, term, trunc, info = env.step(1)
            if term or trunc:
                m_veh = EpisodeMetricsInfo.model_validate(
                    info["episode_info"]["metrics"]
                )
                break
        assert m_veh is not None
        veh_events = [e for e in m_veh.infractions if e.type == "collision_vehicle"]
        assert len(veh_events) == 1
        assert veh_events[0].npc_id is not None
        assert veh_events[0].classification == "rear_end"

        # 2. Pedestrian hit on jaywalk (seed where coast/gas hits pedestrian)
        m_ped = None
        for seed in range(10):
            env.reset(seed=seed, options={"scene": "jaywalk", "level": 1})
            for _ in range(60):
                _, _, term, trunc, info = env.step(0)
                if term or trunc:
                    cand = EpisodeMetricsInfo.model_validate(
                        info["episode_info"]["metrics"]
                    )
                    if any(e.type == "collision_pedestrian" for e in cand.infractions):
                        m_ped = cand
                        break
            if m_ped is not None:
                break
        assert m_ped is not None
        ped_events = [e for e in m_ped.infractions if e.type == "collision_pedestrian"]
        assert len(ped_events) == 1
        assert ped_events[0].npc_id is not None
        assert ped_events[0].classification == "pedestrian"

        # 3. Layout hit (steer sharply off drivable road into non-drivable)
        env.reset(
            seed=0,
            options={
                "scene": "lead_brake",
                "level": 1,
                "lead_gap": 40.0,
                "ego_speed": 8.0,
            },
        )
        m_lay = None
        for _ in range(60):
            _, _, term, trunc, info = env.step(3)  # gas + steer left into curb/building
            if term or trunc:
                m_lay = EpisodeMetricsInfo.model_validate(
                    info["episode_info"]["metrics"]
                )
                break
        assert m_lay is not None
        lay_events = [e for e in m_lay.infractions if e.type == "collision_layout"]
        assert len(lay_events) == 1
    finally:
        env.close()


def test_vector_collation_when_optional_ttc_and_infractions_differ_across_slots():
    # Build two real episode infos: slot 0 has finite min_ttc_s & collision_vehicle,
    # slot 1 has no finite min_ttc_s (omitted) & empty infractions.
    env = CarlaBEV(_env_cfg(max_episode_duration_s=1.0))
    try:
        env.reset(
            seed=0,
            options={
                "scene": "lead_brake",
                "level": 1,
                "lead_gap": 6.0,
                "lead_speed": 0.0,
                "brake_delay": 50.0,
                "ego_speed": 10.0,
            },
        )
        info_hit = None
        for _ in range(40):
            _, _, term, trunc, info = env.step(1)
            if term or trunc:
                info_hit = info
                break

        env.reset(seed=0, options={"num_vehicles": 0, "route_dist_range": [50, 100]})
        info_clean = None
        for _ in range(20):
            _, _, term, trunc, info = env.step(0)
            if term or trunc:
                info_clean = info
                break
    finally:
        env.close()

    assert info_hit is not None and info_clean is not None
    assert "min_ttc_s" in info_hit["metrics"]
    assert "min_ttc_s" not in info_clean["metrics"]
    assert len(info_hit["episode_info"]["metrics"]["infractions"]) >= 1
    assert info_clean["episode_info"]["metrics"]["infractions"] == []

    class _Replay(gym.Env):
        observation_space = gym.spaces.Box(0, 1, (1,))
        action_space = gym.spaces.Discrete(2)

        def __init__(self, payload):
            self._payload = payload

        def reset(self, *, seed=None, options=None):
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(1, dtype=np.float32), 0.0, True, False, self._payload

    for order in ((info_hit, info_clean), (info_clean, info_hit)):
        envs = gym.vector.SyncVectorEnv([lambda p=p: _Replay(p) for p in order])
        try:
            envs.reset()
            _, _, _, _, merged = envs.step(np.zeros(2, dtype=int))
            has_hit_first = order[0] is info_hit
            expected_mask = [has_hit_first, not has_hit_first]
            assert merged["metrics"]["_min_ttc_s"].tolist() == expected_mask
            assert merged["episode_info"]["metrics"]["ttc"]["_min_ttc_s"].tolist() == (
                expected_mask
            )
            infr = merged["episode_info"]["metrics"]["infractions"]
            assert len(infr[0 if has_hit_first else 1]) >= 1
            assert infr[1 if has_hit_first else 0] == []
        finally:
            envs.close()
