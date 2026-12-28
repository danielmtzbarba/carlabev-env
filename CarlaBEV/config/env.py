from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from CarlaBEV.config.action_profiles import (
    get_action_profile_spec,
    list_action_profile_ids,
)
from CarlaBEV.config.difficulty import (
    list_difficulty_preset_ids,
    list_route_extent_ids,
    list_speed_profile_ids,
    list_traffic_density_ids,
)
from CarlaBEV.config.reward_profiles import (
    get_reward_profile_spec,
    list_reward_profile_ids,
)
from CarlaBEV.envs.geometry import MetricFrame
from CarlaBEV.envs.utils import asset_path
from CarlaBEV.src.scenes.scenarios.specs import (
    list_scenario_ids,
    list_scenario_preset_ids,
)
from CarlaBEV.config.autopilot import AutopilotConfig


ObsMode = Literal["bev_rgb", "bev_semantic", "bev_class", "vector"]
SemanticMaskCh = Literal[
    "binary", "2-class", "4-class", "5-class", "6-class", "7-class"
]
TemporalFusionMode = Literal["stack", "vehicle_temporal", "vehicle_weighted"]
ActionMode = Literal["discrete", "continuous"]
RewardMode = Literal["shaping", "carl"]
RenderMode = Literal["human", "rgb_array"]


LEGACY_ACTION_PROFILE_IDS: dict[str, str] = {
    "discrete": "discrete9_v1",
    "continuous": "continuous_gsb_v1",
}
LEGACY_REWARD_PROFILE_IDS: dict[str, str] = {
    "carl": "carl_base_v1",
    "shaping": "shaping_base_v1",
}


class EnvConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        populate_by_name=True,
    )

    seed: int = 0
    # Wall-clock frame cap for render_mode="human". None = real time (1 / physics_dt).
    fps: int | None = None
    physics_dt: float = 0.1
    action_repeat: int = 1
    """Physics sub-steps per ``env.step()``: the action is held for ``action_repeat * physics_dt`` seconds, rewards are summed, termination latches at the first terminal sub-step and one observation is rendered at the boundary."""
    display_fps: int | None = None
    """Human viewer only: present interpolated frames at this wall-clock rate in real time (e.g. 30/60) instead of one frame per control step. Mutually exclusive with ``fps``."""
    size: int = 128
    window_size: int | None = Field(default=None, gt=0)
    """Human window side in pixels; None = ``size``. Does not affect observations."""
    # --- Unit contract (SI).
    ego_accel_mps2: float = 4.5
    ego_brake_decel_mps2: float = 6.0
    ego_steer_response_tau_s: float = 0.1
    """First-order steering lag time constant (s); 0.0 disables steering lag."""
    ego_max_speed_mps: float = 20.0
    """Physical top-speed ceiling for the ego vehicle (m/s), decoupled from road speed_limit_mps."""
    speed_limit_mps: float = 35.0 / 3.6
    proximity_radius_m: float = 32.0
    geometry_profile: Literal["legacy", "realistic"] = "realistic"
    """Actor footprints: realistic oriented boxes (car 4.5 x 1.8 m, rear-axle referenced) and 0.3 m pedestrian circles (default since Phase 6), or the legacy 1.25 m axis-aligned squares."""
    env_id: str = "CarlaBEV-v0"
    map_name: str = "Town01"
    obs_size: tuple[int, int] = (128, 128)
    obs_mode: ObsMode = "bev_semantic"
    semantic_mask_ch: SemanticMaskCh = "6-class"
    pedestrian_min_obs_px: int = 0
    """Optional minimum rendered width/height (px) for pedestrians in semantic BEV observations (0 = off; collision geometry unchanged)."""
    temporal_fusion_mode: TemporalFusionMode = "stack"
    fov_masked: bool = False
    ego_anchor_x_frac: float = 0.5
    ego_anchor_y_frac: float = 0.5
    frame_stack: int = 4

    action_mode: ActionMode = "discrete"
    action_profile_id: str | None = None
    render_mode: RenderMode = "human"
    # --- Episode horizon. Defined in simulated seconds; resolved to steps through physics_dt.
    max_episode_duration_s: float | None = None
    """None = derive from the legacy ``max_actions`` step count at ``physics_dt`` (5000 x 0.1 s = 500 s)."""
    offroad_terminate_after_s: float = 4.0
    max_actions: int = 5000
    """Legacy horizon in steps; used only when ``max_episode_duration_s`` is None."""
    scenes_path: str = "assets/scenes"
    reward_mode: RewardMode = "carl"
    reward_profile_id: str | None = None

    traffic_enabled: bool = True
    signals_enabled: bool = False
    """Spawn town traffic lights in procedural navigation scenes (off by default)."""
    traffic_lifecycle_enabled: bool = True
    """Recycle finished background vehicles onto new out-of-view routes to keep traffic density."""
    traffic_respawn_margin_m: float = 10.0
    traffic_route_end: Literal["despawn", "stop"] = "despawn"
    """What a recyclable vehicle does at the end of its route. ``despawn``: leave the road at once and re-enter
    out of view. ``stop``: stay in the lane until the ego is far enough away. Needs the traffic lifecycle."""
    # --- Traffic rules (Phase 4). Each switch is independent for attribution.
    car_following: Literal["idm", "legacy"] = "idm"
    """Background car-following: IDM on bumper-to-bumper gaps (default) or the legacy TTC table."""
    traffic_signals_enabled: bool = True
    """Vehicles stop at red/yellow stop lines controlling their heading (adversaries may opt out)."""
    junction_right_of_way_enabled: bool = True
    """Vehicles yield at junction zones to traffic inside or arriving earlier from another approach."""
    junction_radius_m: float = 9.0
    """Radius of the circular right-of-way zone around each canonical junction centre."""
    route_direction_metrics_enabled: bool = False
    autopilot_info: bool = False
    """Add ``info['autopilot']`` (reference action of the rule-based policy) after reset and every step."""
    autopilot: AutopilotConfig = Field(default_factory=AutopilotConfig)
    metrics_trace: bool = False
    """Opt-in per-step kinematic trace in ``episode_info['metrics']['trace']``."""
    metrics_ttc_thresholds_s: tuple[float, ...] = (1.0, 2.0)
    """Time-to-collision thresholds (s) accumulated in ``episode_info['metrics']['ttc']['time_below_ttc_s']``."""
    metrics_route_deviation_m: float = 15.0
    """Reward-independent distance-to-waypoint threshold (m) used to record a ``route_deviation`` infraction event."""
    # --- Static-map contact (Stage 7). ``footprint``: the ego's oriented body is sampled against the
    # class raster — touching a non-drivable pixel with any part of the body is a collision and the
    # ego is off-road when >= 50% of the footprint leaves the drivable area. ``center``: legacy single
    # pixel under the state point (the rear axle with the realistic footprint).
    map_collision_mode: Literal["footprint", "center"] = "footprint"
    map_offroad_footprint_fraction: float = 0.5
    """Fraction of the ego footprint off the drivable area from which the ego counts as off-road (footprint mode)."""
    map_contact_inset_m: float = 0.25
    """Raster tolerance: the footprint sampled against the map is shrunk by this much on every side (half a 0.5 m pixel at 128 px)."""
    npc_map_contact_metrics_enabled: bool = True
    """Tally NPC-body contact with sidewalk / non-drivable pixels (episode_info npc_*_contact_fraction)."""
    # --- NPC route geometry. ``fillet_v2``: sharp route vertices become feasible arcs, the path is
    # resampled at 1 m and the target speed is capped on curves. ``legacy``: Savitzky-Golay smoothing with raw
    # fallback, no curvature awareness (reproduces pre-Stage-7 NPC motion).
    # ``fillet_v1`` preserves pre-adjustment curvature for historical replay.
    npc_route_geometry: Literal["fillet_v1", "fillet_v2", "legacy"] = "fillet_v2"
    npc_fillet_target_radius_m: float = 6.0
    npc_curve_lat_accel_mps2: float = 2.5
    scene_library_enabled: bool = True
    scene_library_path: str = "CarlaBEV/assets/scenes/scene_library.db"
    scene_library_read_only: bool = False
    """Open the library with SQLite ``mode=ro``: no schema migration, no usage counters, no insert/delete.
    The file and its schema must already exist (immutable corpus)."""
    scene_library_require_hit: bool = False
    """Strict corpus replay: a cacheable (random-navigation) reset whose scene is not in the library raises
    ``SceneLibraryMissError`` instead of generating. Scenario/authored resets never use the library and are
    unaffected. Requires ``scene_library_enabled=True``."""
    scene_library_generator_version: str = "role_traffic_v3"
    # --- Variation layer (docs/history/replay_and_scene_cache_plan.md): seeded, instantiation-time
    # perturbations of a cached scene. Never part of the scene identity / cache key.
    variation_policy: Literal["frozen", "per_reset"] = "frozen"
    """``frozen``: a reset without ``variation_seed`` replays the scene's frozen realization (evaluation, replay).
    ``per_reset``: derive a variation seed from (scene_seed, reset index) for training diversity; the seed is
    recorded in ``scene_descriptor.variation_seed`` and must be passed explicitly to replay that episode."""
    variation_profile: str = "spawn_phase_v1"
    """Default variation profile (``spawn_v1`` = legacy ±1-step offsets only, ``spawn_phase_v1`` = training default)."""

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_fields(cls, data: Any):
        if not isinstance(data, dict):
            return data

        normalized = dict(data)

        if "obs_mode" not in normalized:
            obs_space = normalized.get("obs_space")
            masked = normalized.get("masked")
            if obs_space == "vector":
                normalized["obs_mode"] = "vector"
            elif masked is False:
                normalized["obs_mode"] = "bev_rgb"
            else:
                normalized["obs_mode"] = "bev_semantic"

        if "action_mode" not in normalized and "action_space" in normalized:
            normalized["action_mode"] = normalized["action_space"]

        if "reward_mode" not in normalized and "reward_type" in normalized:
            normalized["reward_mode"] = (
                "carl" if normalized["reward_type"] == "carl" else "shaping"
            )

        action_profile_id = normalized.get("action_profile_id")
        if action_profile_id is None:
            action_mode = normalized.get("action_mode", "discrete")
            normalized["action_profile_id"] = LEGACY_ACTION_PROFILE_IDS.get(
                action_mode, "discrete9_v1"
            )

        reward_profile_id = normalized.get("reward_profile_id")
        if reward_profile_id is None:
            reward_mode = normalized.get("reward_mode", "carl")
            normalized["reward_profile_id"] = LEGACY_REWARD_PROFILE_IDS.get(
                reward_mode, "carl_base_v1"
            )

        return normalized

    @model_validator(mode="after")
    def _validate_values(self):
        if self.frame_stack < 1:
            raise ValueError("frame_stack must be >= 1")
        if self.temporal_fusion_mode != "stack":
            if self.obs_mode != "bev_semantic":
                raise ValueError(
                    "temporal_fusion_mode requires obs_mode='bev_semantic'"
                )
            if self.frame_stack < 3:
                raise ValueError("temporal_fusion_mode requires frame_stack >= 3")
            if self.semantic_mask_ch not in {
                "4-class",
                "5-class",
                "6-class",
                "7-class",
            }:
                raise ValueError(
                    "temporal_fusion_mode requires a semantic_mask_ch with a vehicle channel "
                    "(one of: '4-class', '5-class', '6-class', '7-class')"
                )
        if self.obs_size[0] < 1 or self.obs_size[1] < 1:
            raise ValueError("obs_size dimensions must be >= 1")
        if self.pedestrian_min_obs_px < 0:
            raise ValueError("pedestrian_min_obs_px must be >= 0")
        if not (0.0 < self.physics_dt <= 1.0):
            raise ValueError("physics_dt must be a positive number of seconds <= 1.0")
        for name in (
            "ego_accel_mps2",
            "ego_brake_decel_mps2",
            "ego_max_speed_mps",
            "speed_limit_mps",
            "proximity_radius_m",
        ):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0")
        if self.ego_steer_response_tau_s < 0.0:
            raise ValueError("ego_steer_response_tau_s must be >= 0")
        if (
            self.max_episode_duration_s is not None
            and not self.max_episode_duration_s > 0.0
        ):
            raise ValueError("max_episode_duration_s must be > 0 seconds")
        if not self.offroad_terminate_after_s > 0.0:
            raise ValueError("offroad_terminate_after_s must be > 0 seconds")
        if not self.metrics_route_deviation_m > 0.0:
            raise ValueError("metrics_route_deviation_m must be > 0 meters")
        for thr in self.metrics_ttc_thresholds_s:
            if not (thr > 0.0 and thr != float("inf") and thr == thr):
                raise ValueError(
                    "metrics_ttc_thresholds_s entries must be finite and > 0 seconds"
                )
        if not (0.0 < self.map_offroad_footprint_fraction <= 1.0):
            raise ValueError("map_offroad_footprint_fraction must be in (0, 1]")
        if self.map_contact_inset_m < 0.0:
            raise ValueError("map_contact_inset_m must be >= 0")
        if self.scene_library_require_hit and not self.scene_library_enabled:
            raise ValueError(
                "scene_library_require_hit=True requires scene_library_enabled=True"
            )
        if self.max_actions < 1:
            raise ValueError("max_actions must be >= 1")
        # The metric frame (map assets, routes, anchors) is defined per map and supported surface scale.
        MetricFrame.require_size(self.size)
        MetricFrame.visible_meters_for_map(self.map_name)
        if self.fps is not None and self.fps < 1:
            raise ValueError("fps must be >= 1 or None for real-time pacing")
        if self.action_repeat < 1:
            raise ValueError("action_repeat must be >= 1")
        if self.display_fps is not None:
            if self.display_fps < 1:
                raise ValueError("display_fps must be >= 1 or None")
            if self.fps is not None:
                raise ValueError(
                    "display_fps (interpolated real-time viewer) and fps (frame cap) are mutually exclusive"
                )
        if not 0.0 <= self.ego_anchor_x_frac <= 1.0:
            raise ValueError("ego_anchor_x_frac must be within [0.0, 1.0]")
        if not 0.0 <= self.ego_anchor_y_frac <= 1.0:
            raise ValueError("ego_anchor_y_frac must be within [0.0, 1.0]")

        action_spec = get_action_profile_spec(self.action_profile_id)
        reward_spec = get_reward_profile_spec(self.reward_profile_id)
        if action_spec.action_mode != self.action_mode:
            raise ValueError(
                f"action_profile_id={self.action_profile_id!r} resolves to action_mode={action_spec.action_mode!r}, "
                f"but EnvConfig.action_mode={self.action_mode!r}"
            )
        if reward_spec.family != self.reward_mode:
            raise ValueError(
                f"reward_profile_id={self.reward_profile_id!r} resolves to reward_mode={reward_spec.family!r}, "
                f"but EnvConfig.reward_mode={self.reward_mode!r}"
            )

        map_dir = Path(asset_path) / self.map_name
        prefix = self.map_name.lower()
        sem_path = map_dir / f"{self.map_name}-{self.size}-sem.png"
        rgb_path = map_dir / f"{self.map_name}-{self.size}-rgb.png"
        lanes_path = map_dir / f"{prefix}-lanes.json"
        lights_path = map_dir / f"{prefix}-lights.json"
        missing = [
            str(path)
            for path in (sem_path, rgb_path, lanes_path, lights_path)
            if not path.exists()
        ]
        if missing:
            raise ValueError(
                f"map_name='{self.map_name}' is missing required assets: {missing}"
            )
        return self

    @computed_field(return_type=str)
    @property
    def obs_space(self) -> str:
        return "vector" if self.obs_mode == "vector" else "bev"

    @computed_field(return_type=bool)
    @property
    def masked(self) -> bool:
        return self.obs_mode == "bev_semantic"

    @computed_field(return_type=str)
    @property
    def action_space(self) -> str:
        return self.action_mode

    @computed_field(return_type=str)
    @property
    def reward_type(self) -> str:
        return "carl" if self.reward_mode == "carl" else "shaping"


class RunConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        populate_by_name=True,
    )

    env: EnvConfig = Field(default_factory=EnvConfig)
    exp_name: str = "carlabev-run"
    num_envs: int = 1
    seed: int = 1
    capture_video: bool = False
    capture_every: int = 50
    video_output_dir: str | None = None
    video_episode_indices: list[int] | None = None
    video_name_prefix: str = "rl-video"
    cuda: bool = True
    torch_deterministic: bool = True

    @model_validator(mode="after")
    def _validate_values(self):
        if self.num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        return self


def _to_mapping(value: Any):
    if isinstance(value, (EnvConfig, RunConfig)):
        return value
    if isinstance(value, dict):
        return value
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "__dict__"):
        return {key: val for key, val in vars(value).items() if not key.startswith("_")}
    return value


def _to_env_mapping(value: Any):
    raw = _to_mapping(value)
    if isinstance(raw, EnvConfig):
        return raw
    if not isinstance(raw, dict):
        return raw
    env = {
        key: val
        for key, val in raw.items()
        if key
        in {
            "seed",
            "fps",
            "physics_dt",
            "action_repeat",
            "display_fps",
            "size",
            "ego_accel_mps2",
            "ego_brake_decel_mps2",
            "ego_steer_response_tau_s",
            "ego_max_speed_mps",
            "speed_limit_mps",
            "proximity_radius_m",
            "max_episode_duration_s",
            "offroad_terminate_after_s",
            "geometry_profile",
            "env_id",
            "map_name",
            "obs_size",
            "semantic_mask_ch",
            "pedestrian_min_obs_px",
            "temporal_fusion_mode",
            "fov_masked",
            "ego_anchor_x_frac",
            "ego_anchor_y_frac",
            "frame_stack",
            "render_mode",
            "max_actions",
            "scenes_path",
            "traffic_enabled",
            "signals_enabled",
            "traffic_lifecycle_enabled",
            "traffic_route_end",
            "traffic_respawn_margin_m",
            "car_following",
            "traffic_signals_enabled",
            "junction_right_of_way_enabled",
            "junction_radius_m",
            "route_direction_metrics_enabled",
            "metrics_trace",
            "metrics_ttc_thresholds_s",
            "metrics_route_deviation_m",
            "map_collision_mode",
            "map_offroad_footprint_fraction",
            "map_contact_inset_m",
            "npc_map_contact_metrics_enabled",
            "npc_route_geometry",
            "npc_fillet_target_radius_m",
            "npc_curve_lat_accel_mps2",
            "scene_library_enabled",
            "scene_library_path",
            "scene_library_read_only",
            "scene_library_require_hit",
            "scene_library_generator_version",
            "variation_policy",
            "variation_profile",
            "action_profile_id",
            "reward_profile_id",
        }
    }
    if "obs_mode" in raw:
        env["obs_mode"] = raw["obs_mode"]
    elif raw.get("obs_space") == "vector":
        env["obs_mode"] = "vector"
    elif raw.get("masked") is False:
        env["obs_mode"] = "bev_rgb"
    else:
        env["obs_mode"] = "bev_semantic"

    if "action_mode" in raw:
        env["action_mode"] = raw["action_mode"]
    elif "action_space" in raw:
        env["action_mode"] = raw["action_space"]

    if "reward_mode" in raw:
        env["reward_mode"] = raw["reward_mode"]
    elif "reward_type" in raw:
        env["reward_mode"] = "carl" if raw["reward_type"] == "carl" else "shaping"
    return env


def _to_run_mapping(value: Any):
    raw = _to_mapping(value)
    if isinstance(raw, RunConfig):
        return raw
    if not isinstance(raw, dict):
        return raw
    mapping = {}
    if "env" in raw:
        mapping["env"] = _to_env_mapping(raw["env"])
    allowed = {
        "exp_name",
        "num_envs",
        "seed",
        "capture_video",
        "capture_every",
        "video_output_dir",
        "video_episode_indices",
        "video_name_prefix",
        "cuda",
        "torch_deterministic",
    }
    for key, val in raw.items():
        if key in allowed:
            mapping[key] = val
    return mapping


def validate_env_config(cfg: EnvConfig | dict[str, Any]) -> EnvConfig:
    if isinstance(cfg, EnvConfig):
        return cfg
    return EnvConfig.model_validate(_to_env_mapping(cfg))


def validate_run_config(cfg: RunConfig | dict[str, Any]) -> RunConfig:
    run_cfg = (
        cfg
        if isinstance(cfg, RunConfig)
        else RunConfig.model_validate(_to_run_mapping(cfg))
    )
    if run_cfg.env.obs_mode in {"vector", "bev_class"}:
        raise ValueError(
            f"obs_mode={run_cfg.env.obs_mode!r} is not supported through make_env()/wrap_env() yet. "
            "Use CarlaBEV() directly for vector or class-id observations."
        )
    return run_cfg


def resolve_env_profiles(env_cfg: EnvConfig | dict[str, Any]) -> dict[str, Any]:
    cfg = validate_env_config(env_cfg)
    action_spec = get_action_profile_spec(cfg.action_profile_id)
    reward_spec = get_reward_profile_spec(cfg.reward_profile_id)
    return {
        "action": action_spec.model_dump(mode="python"),
        "reward": reward_spec.model_dump(mode="python"),
    }


def get_env_capabilities() -> dict[str, Any]:
    maps_root = Path(asset_path)
    maps = sorted(
        path.name
        for path in maps_root.iterdir()
        if path.is_dir() and (path / f"{path.name}-1024-sem.png").exists()
    )
    semantic_mask_channels = [
        "binary",
        "2-class",
        "4-class",
        "5-class",
        "6-class",
        "7-class",
    ]
    temporal_fusion_modes = ["stack", "vehicle_temporal", "vehicle_weighted"]
    return {
        "maps": maps,
        "obs_modes": ["bev_rgb", "bev_semantic", "vector"],
        "semantic_mask_channels": semantic_mask_channels,
        "semantic_mask_ch": semantic_mask_channels,
        "temporal_fusion_modes": temporal_fusion_modes,
        "temporal_fusion_mode": temporal_fusion_modes,
        "action_modes": ["discrete", "continuous"],
        "action_profile_ids": list_action_profile_ids(),
        "reward_modes": ["shaping", "carl"],
        "reward_profile_ids": list_reward_profile_ids(),
        "difficulty_preset_ids": list_difficulty_preset_ids(),
        "route_extent_ids": list_route_extent_ids(),
        "traffic_density_ids": list_traffic_density_ids(),
        "speed_profile_ids": list_speed_profile_ids(),
        "render_modes": ["human", "rgb_array"],
        "supports_vector_make_env": False,
        "scenario_ids": list_scenario_ids(),
        "scenario_preset_ids": list_scenario_preset_ids(),
    }
