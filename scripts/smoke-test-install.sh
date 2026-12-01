#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: bash scripts/smoke-test-install.sh DIST_FILE" >&2
    exit 2
fi

distribution="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

python -m venv "$work_dir/venv"
cd "$work_dir"
unset PYTHONPATH
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
venv_python="$work_dir/venv/bin/python"
"$venv_python" -m pip install "$distribution"
"$venv_python" -m pip check
"$venv_python" - <<'PY'
from importlib.metadata import version

import gymnasium as gym

import CarlaBEV
from CarlaBEV.config import EnvConfig, RunConfig
from CarlaBEV.envs import make_env

assert CarlaBEV.__version__ == version("CarlaBEV")
assert gym.spec("CarlaBEV/CarlaBEV-v0")
env = make_env(RunConfig(env=EnvConfig(render_mode="rgb_array")))
try:
    observation, _ = env.reset(seed=42)
    assert env.observation_space.contains(observation)
    observation, *_ = env.step(env.action_space.sample())
    assert env.observation_space.contains(observation)
finally:
    env.close()
PY
"$work_dir/venv/bin/carlabev" run sim --size 512 --control idle --episodes 1 \
    --max-episode-duration-s 0.2 --seed 42 --no-log
