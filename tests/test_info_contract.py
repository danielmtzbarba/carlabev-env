"""Public ``info`` must survive Gymnasium's vector merging (one type per key, no None)."""

import gymnasium as gym
import numpy as np
import pytest

from CarlaBEV.config import EnvConfig, RunConfig
from CarlaBEV.envs import CarlaBEV, make_env

TRAFFIC = {"num_vehicles": 25, "route_dist_range": [50, 150]}
NO_TRAFFIC = {"num_vehicles": 0, "route_dist_range": [50, 150]}
CASES = [NO_TRAFFIC, TRAFFIC] + [
    {"scene": scene, "level": 1}
    for scene in ("lead_brake", "jaywalk", "red_light_runner")
]


def env_config(**overrides):
    return EnvConfig(render_mode="rgb_array", scene_library_enabled=False, **overrides)


def leaves(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, f"{path}.{key}")
    else:
        yield path, value


def rollout(env, options, seed, steps=150):
    rng = np.random.default_rng(seed)
    _, info = env.reset(seed=seed, options=dict(options))
    yield info
    for _ in range(steps):
        _, _, terminated, truncated, info = env.step(int(rng.choice([1, 1, 1, 3, 4])))
        yield info
        if terminated or truncated:
            return


def kind_of(value):
    if isinstance(value, float):
        return "float"
    if isinstance(value, np.ndarray):
        return "array"
    return type(value).__name__


def test_no_none_and_one_type_per_key():
    env = CarlaBEV(env_config())
    types = {}
    for options in CASES:
        for seed in range(3):
            for info in rollout(env, options, seed):
                for path, value in leaves(info):
                    assert value is not None, path
                    types.setdefault(path, set()).add(kind_of(value))
    env.close()
    assert {p: t for p, t in types.items() if len(t) > 1} == {}
    assert types[".collision.actor_id"] == {"str"}


@pytest.mark.parametrize("vehicles", [0, 25])
def test_vector_env_steps_through_checkpoints(vehicles):
    envs = make_env(RunConfig(num_envs=3, env=env_config()))
    options = {"num_vehicles": vehicles, "route_dist_range": [50, 150]}
    envs.reset(seed=[0, 1, 2], options=dict(options))
    checkpoints = 0
    for step in range(120):
        _, _, terminated, truncated, info = envs.step(np.array([1, 1, 1]))
        collision = info["collision"]
        if "collided" in collision:
            checkpoints += int((collision["collided"] == "target").sum())
        done = terminated | truncated
        if done.any():
            envs.reset(
                seed=[step, step + 1, step + 2],
                options={**options, "reset_mask": done},
            )
    envs.close()
    assert checkpoints


class Replay(gym.Env):
    """Replays recorded infos so chosen ones can meet in one vector step."""

    observation_space = gym.spaces.Box(0, 1, (1,))
    action_space = gym.spaces.Discrete(2)

    def __init__(self, info):
        self.info = info

    def reset(self, *, seed=None, options=None):
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(1, dtype=np.float32), 0.0, False, False, self.info


def test_checkpoint_goal_and_no_collision_merge_in_any_order():
    env = CarlaBEV(env_config())
    found = {}
    # The hero spawns on the first checkpoint. The goal is visited in its own
    # episode: the last checkpoint overlaps it and would consume it.
    for index in (-1, 2):
        env.reset(seed=0, options=dict(NO_TRAFFIC))
        target = env.map.actor_manager.actors["target"][index]
        env.map.hero.x, env.map.hero.y = target.position
        for _ in range(2):
            info = env.step(0)[-1]
            actor_id = info["collision"].get("actor_id")
            kind = {None: "none", "goal": "goal"}.get(actor_id, "checkpoint")
            found.setdefault(kind, info)
    env.close()
    assert found["checkpoint"]["collision"]["collided"] == "target"
    assert found["goal"]["collision"]["actor_id"] == "goal"

    for order in (
        ("checkpoint", "goal", "none"),
        ("none", "checkpoint", "goal"),
        ("goal", "none", "checkpoint"),
    ):
        envs = gym.vector.SyncVectorEnv([lambda k=k: Replay(found[k]) for k in order])
        envs.reset()
        envs.step(np.zeros(3, dtype=int))
        envs.close()


@pytest.mark.parametrize(
    "vectorization", [gym.vector.SyncVectorEnv, gym.vector.AsyncVectorEnv]
)
def test_envs_with_different_scenes_and_variation_merge(vectorization):
    configs = [
        env_config(),
        env_config(variation_policy="per_reset"),
        env_config(),
    ]
    envs = vectorization([lambda c=c: CarlaBEV(c) for c in configs])
    _, info = envs.reset(seed=[0, 1, 2], options=dict(TRAFFIC))
    for _ in range(40):
        envs.step(np.array([1, 1, 1]))
    envs.close()
    seeds = info["scene_descriptor"]
    assert seeds["_variation_seed"].tolist() == [False, True, False]
