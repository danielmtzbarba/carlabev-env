from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class AutopilotConfig(BaseModel):
    """Parameters of the privileged rule-based driving policy (SI units)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_speed_mps: float | None = Field(default=None, gt=0.0)
    """None = scene speed limit."""
    perception_range_m: float | None = Field(default=None, gt=0.0)
    """Half side of the heading-up square it perceives. None = BEV forward extent."""
    use_signals: bool = True
    lat_accel_max_mps2: float = Field(default=2.0, gt=0.0)
    steer_authority_fraction: float = Field(default=0.9, gt=0.0, le=1.0)
    """Share of the ego's speed-dependent steering limit a planned corner may use."""
    comfort_decel_mps2: float = Field(default=3.0, gt=0.0)
    speed_gain: float = Field(default=1.0, gt=0.0)
    reaction_time_s: float = Field(default=0.3, ge=0.0)
    conflict_horizon_s: float = Field(default=4.0, gt=0.0)
    conflict_margin_m: float = Field(default=0.3, ge=0.0)
    conflict_stop_buffer_m: float = Field(default=1.0, ge=0.0)
    emergency_ttc_s: float = Field(default=1.5, ge=0.0)
