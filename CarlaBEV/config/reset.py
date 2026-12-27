from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from CarlaBEV.config.difficulty import (
    RouteExtentId,
    SpeedProfileId,
    TrafficDensityId,
    get_difficulty_spec,
    resolve_random_navigation_spec,
)
from CarlaBEV.src.scenes.scenarios.specs import (
    build_runtime_scenario_options,
    build_scenario_options_from_config as _build_scenario_options_from_config,
)


class RandomNavigationReset(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    scene_benchmark_id: str | None = None
    scene_profile_id: str | None = None
    scene_split: str | None = None
    difficulty_preset_id: str | None = None
    route_extent: RouteExtentId | None = None
    traffic_density: TrafficDensityId | None = None
    speed_profile: SpeedProfileId | None = None
    signals_enabled: bool | None = None
    num_vehicles: int | None = None
    num_vehicles_near_ego: int | None = None
    route_dist_range: tuple[int, int] | None = None
    ego_target_speed: float | None = None
    vehicle_target_speed: float | None = None
    ego_route_graph: str = "full_vehicle"
    traffic_role_profile: str | None = None
    guaranteed_candidate_role: str | None = None
    route_profile: str | None = None
    route_profile_mix: dict[str, float] | None = None
    min_turns: int | None = None
    max_turns: int | None = None
    intersection_required: bool | None = None
    max_route_attempts: int | None = None
    scene_seed: int | None = None
    route_seed: int | None = None
    traffic_seed: int | None = None
    scenario_seed: int | None = None
    # Variation layer: seeded perturbation of the cached scene (None = frozen realization).
    variation_seed: int | None = None
    variation_profile: str | None = None


class ScenarioPresetReset(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    preset_id: str
    overrides: dict[str, Any] = Field(default_factory=dict)


class AuthoredSceneReset(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    config_file: str
    variation_enabled: bool = False
    variation_seed: int | None = None
    trigger_mode: Literal["non_reactive", "reactive"] | None = None


class ScenarioConfigReset(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    scenario_id: str
    level: int = 1
    trigger_mode: Literal["non_reactive", "reactive"] = "non_reactive"
    anchor_x: int | None = None
    anchor_y: int | None = None
    anchor_frame_size: int = 128
    """Surface raster size ``anchor_x``/``anchor_y`` are expressed in (legacy assets: 128 px)."""
    parameters: dict[str, Any] = Field(default_factory=dict)


ResetRequest = (
    RandomNavigationReset
    | ScenarioPresetReset
    | AuthoredSceneReset
    | ScenarioConfigReset
)


def _attach_reset_mask(options: dict[str, Any], reset_mask):
    if reset_mask is not None:
        options["reset_mask"] = np.asarray(reset_mask, dtype=bool)
    return options


def build_random_navigation_options(
    request: RandomNavigationReset,
    *,
    reset_mask=None,
) -> dict[str, Any]:
    near_ego_defaults = {
        "no_traffic": 0,
        "easy": 2,
        "medium": 4,
        "hard": 6,
    }
    guaranteed_role_defaults = {
        "no_traffic": None,
        "easy": "lead",
        "medium": "mix",
        "hard": "mix",
    }
    resolved = None
    difficulty_preset_id = request.difficulty_preset_id
    if difficulty_preset_id is not None:
        spec = get_difficulty_spec(difficulty_preset_id)
        resolved = resolve_random_navigation_spec(
            route_extent=(
                request.route_extent
                if request.route_extent is not None
                else spec.route_extent
            ),
            traffic_density=(
                request.traffic_density
                if request.traffic_density is not None
                else spec.traffic_density
            ),
            speed_profile=(
                request.speed_profile
                if request.speed_profile is not None
                else spec.speed_profile
            ),
        )
    elif (
        request.route_extent is not None
        or request.traffic_density is not None
        or request.speed_profile is not None
    ):
        resolved = resolve_random_navigation_spec(
            route_extent=(
                RouteExtentId.MEDIUM
                if request.route_extent is None
                else request.route_extent
            ),
            traffic_density=(
                TrafficDensityId.MEDIUM
                if request.traffic_density is None
                else request.traffic_density
            ),
            speed_profile=(
                SpeedProfileId.MEDIUM
                if request.speed_profile is None
                else request.speed_profile
            ),
        )

    options = {
        "scene": "rdm",
        "ego_route_graph": request.ego_route_graph,
    }
    if request.scene_benchmark_id is not None:
        options["scene_benchmark_id"] = str(request.scene_benchmark_id)
    if request.scene_profile_id is not None:
        options["scene_profile_id"] = str(request.scene_profile_id)
    if request.scene_split is not None:
        options["scene_split"] = str(request.scene_split)
    if difficulty_preset_id is not None:
        options["difficulty_preset_id"] = get_difficulty_spec(
            difficulty_preset_id
        ).difficulty_preset_id
    if request.route_extent is not None or resolved is not None:
        options["route_extent"] = str(
            request.route_extent
            if request.route_extent is not None
            else resolved.route_extent
        )
    if request.traffic_density is not None or resolved is not None:
        options["traffic_density"] = str(
            request.traffic_density
            if request.traffic_density is not None
            else resolved.traffic_density
        )
    if request.speed_profile is not None or resolved is not None:
        options["speed_profile"] = str(
            request.speed_profile
            if request.speed_profile is not None
            else resolved.speed_profile
        )
    if request.signals_enabled is not None:
        options["signals_enabled"] = bool(request.signals_enabled)

    route_dist_range = (
        tuple(request.route_dist_range)
        if request.route_dist_range is not None
        else (resolved.route_dist_range if resolved is not None else (30, 130))
    )
    options["route_dist_range"] = list(route_dist_range)

    num_vehicles = (
        int(request.num_vehicles)
        if request.num_vehicles is not None
        else (int(resolved.num_vehicles) if resolved is not None else 16)
    )
    options["num_vehicles"] = num_vehicles

    if request.num_vehicles_near_ego is not None:
        num_vehicles_near_ego = int(request.num_vehicles_near_ego)
    elif difficulty_preset_id is not None:
        num_vehicles_near_ego = int(near_ego_defaults[difficulty_preset_id])
    elif num_vehicles <= 0:
        num_vehicles_near_ego = 0
    else:
        num_vehicles_near_ego = min(int(num_vehicles), 4)
    options["num_vehicles_near_ego"] = num_vehicles_near_ego

    traffic_enabled = (
        bool(num_vehicles > 0)
        if request.traffic_density is None and resolved is None
        else bool(
            resolved.traffic_enabled
            if request.traffic_density is None
            else request.traffic_density != TrafficDensityId.NONE
        )
    )
    options["traffic_enabled"] = traffic_enabled

    ego_target_speed = (
        float(request.ego_target_speed)
        if request.ego_target_speed is not None
        else (float(resolved.ego_target_speed) if resolved is not None else None)
    )
    if ego_target_speed is not None:
        options["ego_target_speed"] = ego_target_speed

    vehicle_target_speed = (
        float(request.vehicle_target_speed)
        if request.vehicle_target_speed is not None
        else (float(resolved.vehicle_target_speed) if resolved is not None else None)
    )
    if vehicle_target_speed is not None:
        options["vehicle_target_speed"] = vehicle_target_speed

    traffic_role_profile = request.traffic_role_profile
    if traffic_role_profile is None and num_vehicles_near_ego > 0:
        traffic_role_profile = "mix"
    if traffic_role_profile is not None:
        options["traffic_role_profile"] = str(traffic_role_profile)

    guaranteed_candidate_role = request.guaranteed_candidate_role
    if guaranteed_candidate_role is None and difficulty_preset_id is not None:
        guaranteed_candidate_role = guaranteed_role_defaults[difficulty_preset_id]
    if guaranteed_candidate_role is not None:
        options["guaranteed_candidate_role"] = str(guaranteed_candidate_role)

    if request.route_profile is not None:
        options["route_profile"] = request.route_profile
    if request.route_profile_mix is not None:
        options["route_profile_mix"] = dict(request.route_profile_mix)
    if request.min_turns is not None:
        options["min_turns"] = int(request.min_turns)
    if request.max_turns is not None:
        options["max_turns"] = int(request.max_turns)
    if request.intersection_required is not None:
        options["intersection_required"] = bool(request.intersection_required)
    if request.max_route_attempts is not None:
        options["max_route_attempts"] = int(request.max_route_attempts)
    if request.scene_seed is not None:
        options["scene_seed"] = int(request.scene_seed)
    if request.route_seed is not None:
        options["route_seed"] = int(request.route_seed)
    if request.traffic_seed is not None:
        options["traffic_seed"] = int(request.traffic_seed)
    if request.scenario_seed is not None:
        options["scenario_seed"] = int(request.scenario_seed)
    if request.variation_seed is not None:
        options["variation_seed"] = int(request.variation_seed)
    if request.variation_profile is not None:
        options["variation_profile"] = str(request.variation_profile)
    return _attach_reset_mask(options, reset_mask)


def build_scenario_preset_options(
    request: ScenarioPresetReset,
    *,
    reset_mask=None,
) -> dict[str, Any]:
    return build_runtime_scenario_options(
        request.preset_id,
        reset_mask=reset_mask,
        overrides=request.overrides,
    )


def build_authored_scene_options(
    request: AuthoredSceneReset,
    *,
    reset_mask=None,
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "config_file": request.config_file,
        "variation_enabled": request.variation_enabled,
    }
    if request.variation_seed is not None:
        options["variation_seed"] = int(request.variation_seed)
    if request.trigger_mode is not None:
        options["trigger_mode"] = str(request.trigger_mode)
    return _attach_reset_mask(options, reset_mask)


def build_scenario_config_options(
    request: ScenarioConfigReset,
    *,
    reset_mask=None,
) -> dict[str, Any]:
    options = dict(request.parameters)
    options["scene"] = request.scenario_id
    options["level"] = int(request.level)
    if request.trigger_mode != "non_reactive" or "trigger_mode" in options:
        options.setdefault("trigger_mode", str(request.trigger_mode))
        if request.trigger_mode != "non_reactive":
            options["trigger_mode"] = str(request.trigger_mode)
    if request.anchor_x is not None:
        options["anchor_x"] = int(request.anchor_x)
    if request.anchor_y is not None:
        options["anchor_y"] = int(request.anchor_y)
    if request.anchor_x is not None or request.anchor_y is not None:
        options["anchor_frame_size"] = int(request.anchor_frame_size)
    return _attach_reset_mask(options, reset_mask)


def build_scenario_options_from_config(
    config: dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    reset_mask=None,
) -> dict[str, Any]:
    return _build_scenario_options_from_config(
        config,
        overrides=overrides,
        reset_mask=reset_mask,
    )


def build_reset_options(request: ResetRequest, *, reset_mask=None) -> dict[str, Any]:
    if isinstance(request, RandomNavigationReset):
        return build_random_navigation_options(request, reset_mask=reset_mask)
    if isinstance(request, ScenarioPresetReset):
        return build_scenario_preset_options(request, reset_mask=reset_mask)
    if isinstance(request, AuthoredSceneReset):
        return build_authored_scene_options(request, reset_mask=reset_mask)
    if isinstance(request, ScenarioConfigReset):
        return build_scenario_config_options(request, reset_mask=reset_mask)
    raise TypeError(f"Unsupported reset request type: {type(request)!r}")
