import pickle

import gymnasium as gym
import pytest

from CarlaBEV.src.managers.scene_library import (
    SceneLibraryInvalidEntryError,
    SceneLibraryMissError,
)

ERRORS = [
    SceneLibraryMissError(
        "key", reason="no entry", seeds={"scene": 1}, options={"a": 2}
    ),
    SceneLibraryInvalidEntryError("key", "missing NPC"),
]


class _FailingEnv(gym.Env):
    observation_space = gym.spaces.Discrete(1)
    action_space = gym.spaces.Discrete(1)

    def __init__(self, error):
        self.error = error

    def reset(self, *, seed=None, options=None):
        raise self.error


def _assert_same(actual, expected):
    assert type(actual) is type(expected)
    assert str(actual) == str(expected)
    assert vars(actual) == vars(expected)


@pytest.mark.parametrize("error", ERRORS, ids=lambda e: type(e).__name__)
def test_error_survives_pickling(error):
    _assert_same(pickle.loads(pickle.dumps(error)), error)


@pytest.mark.parametrize("error", ERRORS, ids=lambda e: type(e).__name__)
def test_async_vector_env_reraises_error(error):
    envs = gym.vector.AsyncVectorEnv([lambda: _FailingEnv(error)])
    try:
        with pytest.raises(type(error)) as excinfo:
            envs.reset()
    finally:
        envs.close(terminate=True)
    _assert_same(excinfo.value, error)
