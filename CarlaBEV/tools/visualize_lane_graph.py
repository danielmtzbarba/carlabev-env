"""Visualize per-town vehicle lane graphs (re-exports ``build_figure`` and ``main``)."""

from __future__ import annotations

from CarlaBEV.tools.visualize_town01_canonical_graph import build_figure, main

__all__ = ["build_figure", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
