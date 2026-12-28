from __future__ import annotations

import argparse
from collections.abc import Sequence

from CarlaBEV.envs.geometry import DEFAULT_MAP_NAME, SUPPORTED_MAPS
from CarlaBEV.src.planning.lane_graph import (
    build_lane_graph,
    save_lane_graph,
    summarize_lane_graph,
    validate_lane_graph,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and validate the directed vehicle lane graph for one or all towns."
    )
    parser.add_argument(
        "--town",
        "--map-name",
        dest="town",
        default=DEFAULT_MAP_NAME,
        help=f"Town name ({', '.join(SUPPORTED_MAPS)}) or 'all' (default: {DEFAULT_MAP_NAME}).",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Serialize the lane graph pickle to the town's asset directory.",
    )
    args = parser.parse_args(argv)

    towns = SUPPORTED_MAPS if str(args.town).lower() == "all" else (str(args.town),)
    for town in towns:
        graph = build_lane_graph(town)
        summary = summarize_lane_graph(graph)
        problems = validate_lane_graph(graph)

        print(f"{town} lane graph summary")
        print(f"  nodes: {summary.node_count}")
        print(f"  edges: {summary.edge_count}")
        print(f"  weak_components: {summary.weak_component_count}")
        print(f"  junctions: {summary.junction_count}")
        print(f"  junction_connectors: {summary.junction_connector_count}")
        print(f"  flow_groups: {summary.flow_groups}")
        print(f"  validation_problems: {len(problems)}")
        for problem in problems:
            print(f"    - {problem}")

        if problems:
            return 1

        if args.write:
            output = save_lane_graph(town_name=town)
            print(f"  wrote: {output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
