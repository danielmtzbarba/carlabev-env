"""``carlabev autopilot rollout``: drive random-navigation scenes with the rule-based policy."""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from CarlaBEV.config import (
    EnvConfig,
    RandomNavigationReset,
    build_random_navigation_options,
    list_action_profile_ids,
    list_difficulty_preset_ids,
)
from CarlaBEV.envs import CarlaBEV
from CarlaBEV.policies import Autopilot, AutopilotConfig


def rollout(env, policy, *, options, seeds):
    records = []
    for seed in seeds:
        env.reset(seed=seed, options=dict(options))
        policy.reset(env)
        constraints, speeds, done = Counter(), [], False
        while not done:
            _, _, terminated, truncated, info = env.step(policy.act(env))
            constraints[policy.last_debug["constraint"]] += 1
            speeds.append(env.map.hero.v_mps)
            done = terminated or truncated
        episode = info["episode_info"]
        records.append(
            {
                "seed": seed,
                "termination": episode["termination"],
                "red_light_violations": episode["red_light_violations"],
                "mean_speed_mps": float(np.mean(speeds)),
                "constraints": constraints,
            }
        )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="carlabev autopilot rollout")
    parser.add_argument(
        "--preset", default="easy", choices=list_difficulty_preset_ids()
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--action-profile", default="discrete30_v1", choices=list_action_profile_ids()
    )
    parser.add_argument("--max-duration-s", type=float, default=180.0)
    parser.add_argument("--perception-range-m", type=float)
    parser.add_argument(
        "--signals",
        action="store_true",
        help="Spawn town traffic lights in random-navigation scenes",
    )
    parser.add_argument("--no-signals", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    config = AutopilotConfig(
        perception_range_m=args.perception_range_m, use_signals=not args.no_signals
    )
    env = CarlaBEV(
        EnvConfig(
            render_mode="rgb_array",
            action_mode="continuous"
            if args.action_profile.startswith("continuous")
            else "discrete",
            action_profile_id=args.action_profile,
            max_episode_duration_s=args.max_duration_s,
            signals_enabled=bool(args.signals),
            scene_library_enabled=False,
        )
    )
    options = build_random_navigation_options(
        RandomNavigationReset(
            difficulty_preset_id=args.preset,
            signals_enabled=bool(args.signals),
        )
    )
    records = rollout(
        env,
        Autopilot(config),
        options=options,
        seeds=range(args.seed, args.seed + args.episodes),
    )
    env.close()

    if args.verbose:
        for record in records:
            print(record)
    terminations = Counter(r["termination"] for r in records)
    print(f"episodes: {len(records)}")
    for name, count in sorted(terminations.items()):
        print(f"{name}: {count} ({100.0 * count / len(records):.1f}%)")
    print(f"red_light_violations: {sum(r['red_light_violations'] for r in records)}")
    print(f"mean_speed_mps: {np.mean([r['mean_speed_mps'] for r in records]):.2f}")
    return 0
