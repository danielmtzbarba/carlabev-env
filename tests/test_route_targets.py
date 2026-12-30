"""Route targets: precedence when several are reached on the same step.

Every target the ego overlaps is consumed on that step, but only one result is
reported. The goal must win over a checkpoint, or it is consumed without ending
the episode and can never be reached again. A vehicle or pedestrian collision
still wins over the goal.
"""

import pytest

from CarlaBEV.config import (
    EnvConfig,
    RandomNavigationReset,
    build_random_navigation_options,
)
from CarlaBEV.envs import CarlaBEV


def _make_env(reward_mode: str, preset: str = "no_traffic", seed: int = 0):
    env = CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            action_mode="discrete",
            action_profile_id="discrete30_v1",
            reward_mode=reward_mode,
            scene_library_enabled=False,
        )
    )
    options = build_random_navigation_options(
        RandomNavigationReset(difficulty_preset_id=preset)
    )
    env.reset(seed=seed, options=options)
    return env


def _place_hero_at_route_index(env, index: int) -> None:
    hero = env.map.hero
    hero.x_m = float(hero.cx_m[index])
    hero.y_m = float(hero.cy_m[index])
    hero.yaw = float(hero.cyaw[index])


def _place_hero_on_goal_with_checkpoint(env):
    """Stand on the goal with the last checkpoint moved onto it."""
    targets = env.map.actor_manager.actors["target"]
    checkpoint, goal = targets[-2], targets[-1]
    assert goal.id == "goal" and checkpoint.id != "goal"
    _place_hero_at_route_index(env, -1)
    checkpoint.position = goal.position.copy()
    return checkpoint, goal


@pytest.mark.parametrize(
    ("reward_mode", "success_reward"), [("carl", 1.0), ("shaping", 18.0)]
)
def test_goal_wins_over_checkpoint_on_same_step(reward_mode, success_reward):
    env = _make_env(reward_mode)
    try:
        checkpoint, goal = _place_hero_on_goal_with_checkpoint(env)
        _, reward, terminated, truncated, info = env.step(0)
        assert info["collision"]["collided"] == "target"
        assert info["collision"]["actor_id"] == "goal"
        assert info["reward"]["cause"] == "success"
        assert terminated is True
        assert truncated is False
        assert reward == pytest.approx(success_reward)
        assert not checkpoint.visible and not goal.visible
    finally:
        env.close()


@pytest.mark.parametrize("reward_mode", ["carl", "shaping"])
def test_checkpoint_alone_is_still_reported(reward_mode):
    env = _make_env(reward_mode)
    try:
        targets = env.map.actor_manager.actors["target"]
        index = len(targets) // 2
        checkpoint = targets[index]
        assert checkpoint.id != "goal"
        _place_hero_at_route_index(env, index)
        _, _, terminated, _, info = env.step(0)
        assert info["collision"]["collided"] == "target"
        assert info["collision"]["actor_id"] != "goal"
        assert info["reward"]["cause"] == "ckpt"
        assert terminated is False
        assert targets[-1].visible
    finally:
        env.close()


def test_vehicle_collision_wins_over_goal_on_same_step():
    env = _make_env("carl", preset="hard")
    try:
        vehicles = [
            v
            for v in env.map.actor_manager.actors["vehicle"]
            if not getattr(v, "despawned", False)
        ]
        assert vehicles, "the hard preset should spawn background vehicles"
        _place_hero_on_goal_with_checkpoint(env)
        hero = env.map.hero
        ctrl = vehicles[0]._controller
        ctrl.x_m, ctrl.y_m, ctrl.yaw = hero.x_m, hero.y_m, hero.yaw

        info = env.map.collision_check()

        assert info["collision"]["collided"] == "vehicle"
        assert info["collision"]["actor_id"] == str(vehicles[0].id)
    finally:
        env.close()
