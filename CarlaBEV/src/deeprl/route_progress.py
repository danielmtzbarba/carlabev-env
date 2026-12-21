"""Vectorized arc-length projection along an ego route polyline."""

from __future__ import annotations

import numpy as np


def cumulative_lengths(route) -> list[float]:
    lengths = [0.0]
    for i in range(1, len(route)):
        dx = route[i][0] - route[i - 1][0]
        dy = route[i][1] - route[i - 1][1]
        lengths.append(lengths[-1] + float(np.hypot(dx, dy)))
    return lengths


class RoutePolyline:
    """Precomputed metric polyline for fast arc-length progress projection."""

    __slots__ = (
        "_ax",
        "_ay",
        "_abx",
        "_aby",
        "_ab_norm2",
        "_seg_len",
        "_cum_len",
        "total_length_m",
    )

    def __init__(self, points_m) -> None:
        pts = np.asarray(points_m, dtype=np.float64)
        if pts.ndim != 2 or len(pts) < 2:
            empty = np.empty(0, dtype=np.float64)
            self._ax = empty
            self._ay = empty
            self._abx = empty
            self._aby = empty
            self._ab_norm2 = empty
            self._seg_len = empty
            self._cum_len = np.zeros(1, dtype=np.float64)
            self.total_length_m = 0.0
            return

        ax = np.ascontiguousarray(pts[:-1, 0])
        ay = np.ascontiguousarray(pts[:-1, 1])
        abx = np.ascontiguousarray(pts[1:, 0] - ax)
        aby = np.ascontiguousarray(pts[1:, 1] - ay)
        ab_norm2 = abx * abx + aby * aby
        seg_len = np.sqrt(ab_norm2)
        cum_len = np.empty(len(pts), dtype=np.float64)
        cum_len[0] = 0.0
        np.cumsum(seg_len, out=cum_len[1:])

        self._ax = ax
        self._ay = ay
        self._abx = abx
        self._aby = aby
        self._ab_norm2 = ab_norm2
        self._seg_len = seg_len
        self._cum_len = cum_len
        self.total_length_m = float(cum_len[-1])

    @classmethod
    def from_surface_route(cls, rx, ry, meters_per_pixel: float) -> RoutePolyline:
        n = min(len(rx), len(ry))
        if n < 2:
            return cls(np.empty((0, 2), dtype=np.float64))
        mpp = float(meters_per_pixel)
        pts = np.empty((n, 2), dtype=np.float64)
        pts[:, 0] = np.asarray(rx[:n], dtype=np.float64) * mpp
        pts[:, 1] = np.asarray(ry[:n], dtype=np.float64) * mpp
        return cls(pts)

    @property
    def cumulative_lengths(self) -> list[float]:
        return self._cum_len.tolist()

    def project(self, px: float, py: float) -> float:
        """Return arc-length progress [m] of the closest point on the route."""
        if len(self._ax) == 0:
            return 0.0
        dx = float(px) - self._ax
        dy = float(py) - self._ay
        t = (dx * self._abx + dy * self._aby) / (self._ab_norm2 + 1e-9)
        np.clip(t, 0.0, 1.0, out=t)
        ex = dx - t * self._abx
        ey = dy - t * self._aby
        dist2 = ex * ex + ey * ey
        idx = int(np.argmin(dist2))
        return float(self._cum_len[idx] + t[idx] * self._seg_len[idx])


def compute_route_progress(px, py, route, route_lengths=None) -> float:
    """Arc-length projection of ``(px, py)`` onto ``route`` (in meters)."""
    return RoutePolyline(route).project(float(px), float(py))
