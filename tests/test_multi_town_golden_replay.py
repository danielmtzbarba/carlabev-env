"""Multi-town golden replay & determinism tests across all 5 supported CARLA towns.

Provides two layers of protection for every town in ``SUPPORTED_MAPS``:
1. **Bit-identical same-machine determinism** (always enforced): two fresh
   environments running the same seeded random-navigation (signals on) and
   high-risk scenario episodes must produce identical trajectory digests.
2. **Committed golden snapshots** under ``tests/physics_time/regression/golden/multi_town/``:
   once locked via ``CARLABEV_REGEN_GOLDEN=1`` after clean 64-1024 raster
   vehicle-footprint validation, every town × suite rollout is checked against
   its committed snapshot within ``atol=1e-7`` (and exact digest under
   ``CARLABEV_STRICT_GOLDEN=1``).
"""

from __future__ import annotations

import json
import os

import pytest

from CarlaBEV.envs.geometry import SUPPORTED_MAPS
from CarlaBEV.src.diagnostics.rollouts import (
    GOLDEN_DIR,
    JAYWALK_OPTIONS,
    LEAD_BRAKE_OPTIONS,
    RANDOM_NAV_OPTIONS,
    assert_trajectories_close,
    make_env,
    rollout,
    scripted_action,
    trajectory_digest,
)

REGEN = os.environ.get("CARLABEV_REGEN_GOLDEN", "") not in ("", "0", "false")
STRICT_DIGEST = os.environ.get("CARLABEV_STRICT_GOLDEN", "") not in ("", "0", "false")

MULTI_TOWN_GOLDEN_DIR = GOLDEN_DIR / "multi_town"

RED_LIGHT_RUNNER_OPTIONS = {
    "scene": "red_light_runner",
    "level": 1,
    "trigger_mode": "reactive",
    "ego_speed": 10.0,
    "adv_speed": 14.0,
}

CASES = {
    "random_nav_signals": {
        "options": {**RANDOM_NAV_OPTIONS, "signals_enabled": True},
        "num_steps": 60,
        "env": {"signals_enabled": True},
    },
    "jaywalk_reactive": {
        "options": {
            **JAYWALK_OPTIONS,
            "level": 1,
            "trigger_mode": "reactive",
            "cross_delay": 1.25,
        },
        "num_steps": 60,
        "env": {},
    },
    "lead_brake_reactive": {
        "options": {
            **LEAD_BRAKE_OPTIONS,
            "level": 2,
            "trigger_mode": "reactive",
            "ego_speed": 10.0,
            "lead_gap": 18.0,
            "brake_delay": 1.25,
        },
        "num_steps": 60,
        "env": {},
    },
    "red_light_runner_reactive": {
        "options": RED_LIGHT_RUNNER_OPTIONS,
        "num_steps": 60,
        "env": {},
    },
}


@pytest.fixture(scope="module", autouse=True)
def _headless_pygame():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def _generate(town: str, case_name: str) -> dict:
    case = CASES[case_name]
    env = make_env(
        map_name=town,
        action_mode="continuous",
        **case.get("env", {}),
    )
    try:
        traj = rollout(
            env,
            options=dict(case["options"]),
            num_steps=case["num_steps"],
            policy=scripted_action,
            seed=7,
        )
    finally:
        env.close()
    traj["town"] = town
    traj["case"] = case_name
    traj["digest"] = trajectory_digest(traj)
    return traj


@pytest.mark.parametrize("town", SUPPORTED_MAPS)
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_multi_town_replay_determinism(town: str, case_name: str):
    """Two independent environments must replay bit-identically on every town."""
    run_a = _generate(town, case_name)
    run_b = _generate(town, case_name)
    assert len(run_a["steps"]) > 5, (town, case_name, len(run_a["steps"]))
    assert run_a["digest"] == run_b["digest"]
    assert_trajectories_close(run_a, run_b, atol=0.0)


@pytest.mark.parametrize("town", SUPPORTED_MAPS)
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_multi_town_golden_snapshot(town: str, case_name: str):
    """Compare against committed multi-town golden snapshots once locked."""
    path = MULTI_TOWN_GOLDEN_DIR / f"{town.lower()}_{case_name}.json"

    if not path.exists() and not REGEN:
        pytest.skip(
            f"Golden snapshot {path.name} not yet locked "
            "(gated on clean 64-1024 raster footprint validation)"
        )

    actual = _generate(town, case_name)
    if REGEN:
        MULTI_TOWN_GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(actual, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        pytest.skip(f"regenerated multi-town golden snapshot {path.name}")

    expected = json.loads(path.read_text(encoding="utf-8"))
    assert len(actual["steps"]) > 5, "rollout too short to be a meaningful snapshot"
    assert_trajectories_close(actual, expected, atol=1e-7)
    if STRICT_DIGEST:
        assert actual["digest"] == expected["digest"]
