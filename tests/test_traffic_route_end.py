import pytest

from CarlaBEV.config import (
    EnvConfig,
    RandomNavigationReset,
    build_random_navigation_options,
)
from CarlaBEV.envs import CarlaBEV


def _env(route_end, seed=0):
    env = CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            scene_library_enabled=False,
            traffic_route_end=route_end,
        )
    )
    env.reset(
        seed=seed,
        options=build_random_navigation_options(
            RandomNavigationReset(difficulty_preset_id="hard")
        ),
    )
    return env


def _finish_next_to_ego(env):
    """Make one background vehicle report that it finished, right beside the ego."""
    vehicle = next(v for v in env.map.actor_manager.actors["vehicle"] if v.recyclable)
    vehicle._controller.x_m = env.map.hero.x_m
    vehicle._controller.y_m = env.map.hero.y_m
    return vehicle


def test_finished_vehicle_is_redispatched_even_in_view():
    env = _env("despawn")
    vehicle = _finish_next_to_ego(env)
    assert env.map.traffic_lifecycle.step([vehicle], env.map.hero, 1.0) == 1
    assert not vehicle.despawned
    env.close()


def test_stop_keeps_the_vehicle_in_view():
    env = _env("stop")
    vehicle = _finish_next_to_ego(env)
    assert env.map.traffic_lifecycle.step([vehicle], env.map.hero, 1.0) == 0
    assert env.map.traffic_lifecycle.stats.despawn_deferred == 1
    env.close()


def test_without_a_spawn_point_the_vehicle_leaves_the_road_and_returns(monkeypatch):
    env = _env("despawn")
    lifecycle, manager = env.map.traffic_lifecycle, env.map.actor_manager
    vehicle = _finish_next_to_ego(env)
    with monkeypatch.context() as patch:
        patch.setattr(lifecycle, "respawn", lambda *args, **kwargs: False)
        lifecycle.step([vehicle], env.map.hero, 1.0)
        assert vehicle.despawned
        assert not manager._has_valid_route(vehicle)
        _, _, _, _, info = env.step(0)
        assert info["collision"]["collided"] != "vehicle"
        assert vehicle.despawned
        assert lifecycle.stats.despawned == 1
    for _ in range(3):
        env.step(0)
    assert not vehicle.despawned
    assert manager._has_valid_route(vehicle)
    env.close()


@pytest.mark.parametrize("seed", [0, 8, 38])
def test_no_finished_traffic_stays_on_the_road(seed):
    env = _env("despawn", seed)
    stopped = {}
    for _ in range(600):
        _, _, terminated, truncated, _ = env.step(0)
        for vehicle in env.map.actor_manager.actors["vehicle"]:
            ctrl = vehicle._controller
            if vehicle.recyclable and env.map.actor_manager._has_valid_route(vehicle):
                at_end = ctrl.target_idx >= len(ctrl.cx) - 1 and ctrl.v_mps == 0.0
                stopped[vehicle] = stopped.get(vehicle, 0) + 1 if at_end else 0
                assert stopped[vehicle] <= 1
        if terminated or truncated:
            break
    env.close()
