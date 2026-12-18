"""Contract of the ``info`` dict returned by ``reset`` and ``step``.

Gymnasium vector envs type each merged key from the first env that reports it,
so every key has exactly one type, and a key without a value is left out rather
than set to ``None``.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict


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


SECTIONS: dict[str, type[InfoSection]] = {
    "collision": CollisionInfo,
    "signals": SignalsInfo,
}


def _without_none(value):
    if not isinstance(value, dict):
        return value
    return {k: _without_none(v) for k, v in value.items() if v is not None}


def public_info(info: dict) -> dict:
    """Check the typed sections and return ``info`` without ``None`` values."""
    for name, model in SECTIONS.items():
        if name in info:
            model.model_validate(info[name])
    return _without_none(info)
