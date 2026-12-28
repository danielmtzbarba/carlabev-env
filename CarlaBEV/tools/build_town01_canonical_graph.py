"""Backward-compatible wrapper around :mod:`CarlaBEV.tools.build_lane_graph`."""

from __future__ import annotations

from CarlaBEV.tools.build_lane_graph import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())
