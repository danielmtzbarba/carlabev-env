"""Background vehicles must spawn no faster than they can stop behind a body ahead."""

import math

import pytest

from CarlaBEV.config import (
    EnvConfig,
    RandomNavigationReset,
    build_random_navigation_options,
)
from CarlaBEV.envs import CarlaBEV
from CarlaBEV.src.geometry.collision import gap_between
from CarlaBEV.src.managers.traffic_lifecycle import (
    SPAWN_AHEAD_LATERAL_M,
    SPAWN_REACTION_TIME_S,
    SPAWN_STOP_MARGIN_M,
    limit_spawn_speed,
    stoppable_speed_mps,
)


def _stopping_distance_m(v, b):
    return v * SPAWN_REACTION_TIME_S + v * v / (2.0 * b)


@pytest.mark.parametrize("gap_m", [0.6, 1.0, 2.6, 5.0, 20.0])
def test_stoppable_speed_stops_with_margin(gap_m):
    v = stoppable_speed_mps(gap_m, 3.5)
    assert v > 0.0
    assert _stopping_distance_m(v, 3.5) == pytest.approx(gap_m - SPAWN_STOP_MARGIN_M)


def test_stoppable_speed_is_zero_inside_margin():
    assert stoppable_speed_mps(SPAWN_STOP_MARGIN_M, 3.5) == 0.0
    assert stoppable_speed_mps(0.0, 3.5) == 0.0


def test_stoppable_speed_for_triage_case():
    # 2.6 m gap behind a standing ego; background vehicles brake at 3.5 m/s^2.
    assert stoppable_speed_mps(2.6, 3.5) == pytest.approx(3.5, abs=0.05)


def _env():
    return CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            action_mode="discrete",
            action_profile_id="discrete30_v1",
            scene_library_enabled=False,
        )
    )


def _reset(env, preset, seed):
    env.reset(
        seed=seed,
        options=build_random_navigation_options(
            RandomNavigationReset(difficulty_preset_id=preset)
        ),
    )


def _nearest_gap_ahead_m(vehicle, others):
    body = vehicle.body()
    hx, hy = math.cos(body.yaw), math.sin(body.yaw)
    gaps = []
    for other in others:
        if other is vehicle:
            continue
        ob = other.body()
        dx, dy = ob.x_m - body.x_m, ob.y_m - body.y_m
        if dx * hx + dy * hy > 0.0 and abs(dy * hx - dx * hy) <= SPAWN_AHEAD_LATERAL_M:
            gaps.append(gap_between(body, ob))
    return min(gaps) if gaps else None


def _assert_all_background_stoppable(env):
    actors = env.map.actor_manager.actors
    vehicles = [v for v in actors["vehicle"] if not v.despawned]
    others = [env.map.hero, *vehicles]
    for v in vehicles:
        if not v.recyclable or v.initial_speed_mps <= 0.0:
            continue
        gap = _nearest_gap_ahead_m(v, others)
        if gap is None:
            continue
        b = v.traffic_max_decel_mps2
        assert (
            _stopping_distance_m(v.initial_speed_mps, b)
            <= gap - SPAWN_STOP_MARGIN_M + 1e-9
        )
        assert v._controller.v_mps == pytest.approx(v.initial_speed_mps)


def test_measured_unstoppable_spawn_is_limited():
    # hard, seed 56: a follower spawned at 4.84 m/s 3.3 m behind the ego.
    env = _env()
    try:
        _reset(env, "hard", 56)
        vehicle = next(
            v
            for v in env.map.actor_manager.actors["vehicle"]
            if v.npc_id == "vehicle:001"
        )
        assert vehicle.initial_speed_mps < 4.84
        _assert_all_background_stoppable(env)
    finally:
        env.close()


@pytest.mark.parametrize(("preset", "seed"), [("hard", 6), ("hard", 36), ("medium", 8)])
def test_background_spawns_are_stoppable(preset, seed):
    env = _env()
    try:
        _reset(env, preset, seed)
        _assert_all_background_stoppable(env)
    finally:
        env.close()


def test_limit_is_deterministic_across_resets():
    env = _env()
    try:
        speeds = []
        for _ in range(2):
            _reset(env, "hard", 36)
            speeds.append(
                [
                    (v.npc_id, v.initial_speed_mps)
                    for v in env.map.actor_manager.actors["vehicle"]
                ]
            )
        assert speeds[0] == speeds[1]
    finally:
        env.close()


class _Stub:
    """Minimal actor with a body and a mutable spawn speed."""

    traffic_max_decel_mps2 = 3.5

    def __init__(self, body, initial_speed_mps=0.0, recyclable=True):
        self._body = body
        self.initial_speed_mps = initial_speed_mps
        self.recyclable = recyclable

    def body(self):
        return self._body

    def limit_initial_speed_mps(self, speed_mps):
        limited = max(0.0, min(float(speed_mps), self.initial_speed_mps))
        changed = limited < self.initial_speed_mps
        self.initial_speed_mps = limited
        return changed


def _body(x_m, y_m=0.0, yaw=0.0):
    from CarlaBEV.src.geometry.body import Body
    from CarlaBEV.src.units import DEFAULT_UNIT_CONTRACT

    return Body(
        DEFAULT_UNIT_CONTRACT.footprints.vehicle_footprint("car"), x_m, y_m, yaw
    )


def test_limit_applies_to_body_ahead_only():
    follower = _Stub(_body(0.0), initial_speed_mps=6.0)
    behind = _Stub(_body(-7.0))
    beside = _Stub(_body(7.0, y_m=3.0))
    assert limit_spawn_speed(follower, [behind, beside]) is False
    assert follower.initial_speed_mps == 6.0

    ahead = _Stub(_body(7.0))
    assert limit_spawn_speed(follower, [behind, beside, ahead]) is True
    gap = gap_between(follower.body(), ahead.body())
    assert follower.initial_speed_mps == pytest.approx(stoppable_speed_mps(gap, 3.5))


def test_limit_never_raises_speed():
    follower = _Stub(_body(0.0), initial_speed_mps=1.0)
    ahead = _Stub(_body(30.0))
    assert limit_spawn_speed(follower, [ahead]) is False
    assert follower.initial_speed_mps == 1.0


def test_scenario_actors_are_not_limited():
    from CarlaBEV.src.managers.actor_manager import ActorManager

    scripted = _Stub(_body(0.0), initial_speed_mps=6.0, recyclable=False)
    scripted._controller = object()
    scripted.despawned = False
    ahead = _Stub(_body(6.0))
    manager = ActorManager.__new__(ActorManager)
    manager.actors = {"agent": ahead, "vehicle": [scripted]}
    manager._limit_background_spawn_speeds()
    assert scripted.initial_speed_mps == 6.0


def test_respawn_limits_speed_behind_standing_body(monkeypatch):
    from CarlaBEV.src.managers import traffic_lifecycle

    calls = []
    monkeypatch.setattr(
        traffic_lifecycle,
        "limit_spawn_speed",
        lambda actor, others: calls.append((actor, list(others))) or True,
    )
    env = _env()
    try:
        _reset(env, "hard", 6)
        manager = env.map.actor_manager
        lifecycle = env.map.traffic_lifecycle
        assert lifecycle is not None, "hard random navigation recycles traffic"
        vehicle = next(v for v in manager.actors["vehicle"] if v.recyclable)
        others = [v for v in manager.actors["vehicle"]]
        for _ in range(50):
            if lifecycle.respawn(vehicle, env.map.hero, 0.0, others=others):
                break
        else:
            pytest.skip("no free respawn point")
        assert calls and calls[-1][0] is vehicle
        assert calls[-1][1][0] is env.map.hero
        assert all(o.kind == "vehicle" for o in calls[-1][1][1:])
    finally:
        env.close()
