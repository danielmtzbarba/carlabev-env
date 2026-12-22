"""Contract of the ``info`` dict returned by ``reset`` and ``step``.

Gymnasium vector envs type each merged key from the first env that reports it,
so every key has exactly one type, and a key without a value is left out rather
than set to ``None``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

METRICS_SCHEMA_VERSION = 1

InfractionType = Literal[
    "collision_pedestrian",
    "collision_vehicle",
    "collision_layout",
    "red_light",
    "route_deviation",
    "offroad_termination",
]


class InfoSection(BaseModel):
    """``None`` in a field means the key is absent from ``info``."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class CollisionInfo(InfoSection):
    collided: str | None = None
    actor_id: str | None = None
    npc_id: str | None = None
    classification: str | None = None
    actors_state: list[Any] | None = None
    min_gap_m: float | None = None
    min_ttc_s: float | None = None
    min_ttc_npc_id: str | None = None
    tile: Any = None
    tile_class: int | None = None
    map_contact: dict[str, Any] | None = None
    map_blocking: bool | None = None
    map_offroad: bool | None = None
    map_collision_mode: str | None = None


class SignalsInfo(InfoSection):
    state: str | None = None
    gap_m: float | None = None
    red_light_violations: int


class StepMetricsInfo(InfoSection):
    """Per-step scalar metrics (final physics substep)."""

    route_progress_m: float
    distance_driven_m: float
    offroad: bool
    min_ttc_s: float | None = None


class OutcomeMetrics(InfoSection):
    termination: str
    truncated: bool
    duration_s: float


class ProgressMetrics(InfoSection):
    route_length_m: float
    route_progress_m: float
    route_completion: float
    distance_driven_m: float
    distance_offroad_m: float


class InfractionEvent(InfoSection):
    type: InfractionType
    t_s: float
    step: int
    npc_id: str | None = None
    classification: str | None = None
    ego_speed_mps: float
    ego_pos_m: list[float] = Field(min_length=2, max_length=2)


class TtcMetrics(InfoSection):
    min_ttc_s: float | None = None
    min_ttc_t_s: float | None = None
    min_ttc_npc_id: str | None = None
    time_below_ttc_s: dict[str, float]


class ComfortExtrema(InfoSection):
    """Episode kinematic extrema in SI units (m/s², m/s³, rad/s, rad/s²)."""

    lon_accel_min: float
    lon_accel_max: float
    abs_lat_accel_max: float
    abs_yaw_rate_max: float
    abs_yaw_accel_max: float
    abs_lon_jerk_max: float
    abs_jerk_mag_max: float


class KinematicTrace(InfoSection):
    """Opt-in per-substep kinematic time series in SI units."""

    t_s: list[float]
    speed_mps: list[float]
    lon_accel_mps2: list[float]
    lat_accel_mps2: list[float]
    yaw_rad: list[float]
    yaw_rate_rad_s: list[float]


class HazardInfo(InfoSection):
    """Episode-level hazard trigger telemetry for scenario episodes."""

    npc_id: str
    trigger_mode: Literal["non_reactive", "reactive"]
    fired: bool
    trigger_t_s: float | None = None


class EpisodeMetricsInfo(InfoSection):
    """Versioned, reward-independent episode metrics under ``episode_info['metrics']``."""

    metrics_schema_version: Literal[1] = METRICS_SCHEMA_VERSION
    outcome: OutcomeMetrics
    progress: ProgressMetrics
    infractions: list[InfractionEvent]
    ttc: TtcMetrics
    comfort: ComfortExtrema
    trace: KinematicTrace | None = None


class AutopilotInfo(InfoSection):
    action: int | list[float]
    action_continuous: list[float]
    constraint: str
    target_speed_mps: float
    conflict_npc_id: str | None = None


SECTIONS: dict[str, type[InfoSection]] = {
    "autopilot": AutopilotInfo,
    "collision": CollisionInfo,
    "signals": SignalsInfo,
    "metrics": StepMetricsInfo,
}


def _without_none(value):
    if isinstance(value, dict):
        return {k: _without_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_without_none(item) for item in value]
    return value


def public_info(info: dict) -> dict:
    """Check the typed sections and return ``info`` without ``None`` values."""
    for name, model in SECTIONS.items():
        if name in info:
            model.model_validate(info[name])
    episode_info = info.get("episode_info")
    if isinstance(episode_info, dict):
        if "metrics" in episode_info:
            EpisodeMetricsInfo.model_validate(episode_info["metrics"])
        if "hazard" in episode_info:
            HazardInfo.model_validate(episode_info["hazard"])
    return _without_none(info)
