import unittest
from importlib.metadata import version
from importlib.resources import files

import numpy as np
from pydantic import ValidationError

from CarlaBEV.config import (
    AuthoredSceneReset,
    EnvConfig,
    RandomNavigationReset,
    RunConfig,
    ScenarioConfigReset,
    ScenarioPresetReset,
    build_authored_scene_options,
    build_random_navigation_options,
    build_scenario_config_options,
    build_scenario_options_from_config,
    build_scenario_preset_options,
    get_action_profile_spec,
    get_difficulty_spec,
    get_env_capabilities,
    get_speed_profile_spec,
    get_traffic_density_spec,
    get_reward_profile_spec,
    get_route_extent_spec,
    resolve_env_profiles,
    validate_env_config,
    validate_run_config,
)
from CarlaBEV.envs import make_env
from CarlaBEV import __version__
from CarlaBEV.tools.debug.cfg import (
    ArgsCarlaBEV,
    EnvConfig as LegacyEnvConfig,
    LoggerConfig,
)


class PublicConfigContractTests(unittest.TestCase):
    def test_package_exposes_version_and_runtime_assets(self):
        package_root = files("CarlaBEV")

        self.assertEqual(__version__, version("CarlaBEV"))
        self.assertTrue(
            (package_root / "assets" / "Town01" / "Town01-128-rgb.png").is_file()
        )
        self.assertTrue(
            (package_root / "assets" / "scenes" / "jaywalk-01.01.json").is_file()
        )

    def test_validate_env_config_normalizes_legacy_fields(self):
        cfg = validate_env_config(
            {
                "map_name": "Town01",
                "obs_space": "bev",
                "masked": False,
                "action_space": "continuous",
                "reward_type": "shaping",
                "render_mode": "rgb_array",
                "max_vehicles": 99,
            }
        )

        self.assertEqual(cfg.obs_mode, "bev_rgb")
        self.assertEqual(cfg.action_mode, "continuous")
        self.assertEqual(cfg.action_profile_id, "continuous_gsb_v1")
        self.assertEqual(cfg.reward_mode, "shaping")
        self.assertEqual(cfg.reward_profile_id, "shaping_base_v1")
        self.assertEqual(cfg.obs_space, "bev")
        self.assertFalse(cfg.masked)
        self.assertFalse(hasattr(cfg, "max_vehicles"))

    def test_validate_env_config_rejects_missing_map_assets(self):
        with self.assertRaises(ValidationError):
            validate_env_config({"map_name": "Town99"})

    def test_validate_run_config_rejects_vector_make_env_path(self):
        with self.assertRaisesRegex(ValueError, "obs_mode='vector'"):
            validate_run_config(
                {
                    "env": {
                        "map_name": "Town01",
                        "obs_mode": "vector",
                        "render_mode": "rgb_array",
                    }
                }
            )

    def test_capabilities_report_public_contract(self):
        capabilities = get_env_capabilities()

        self.assertIn("Town01", capabilities["maps"])
        self.assertIn("discrete", capabilities["action_modes"])
        self.assertIn("discrete9_v1", capabilities["action_profile_ids"])
        self.assertIn("discrete13_v1", capabilities["action_profile_ids"])
        self.assertIn("discrete30_v1", capabilities["action_profile_ids"])
        self.assertIn("no_traffic", capabilities["difficulty_preset_ids"])
        self.assertIn("short", capabilities["route_extent_ids"])
        self.assertIn("dense", capabilities["traffic_density_ids"])
        self.assertIn("fast", capabilities["speed_profile_ids"])
        self.assertIn("bev_semantic", capabilities["obs_modes"])
        self.assertIn("carl", capabilities["reward_modes"])
        self.assertIn("carl_base_v1", capabilities["reward_profile_ids"])
        self.assertFalse(capabilities["supports_vector_make_env"])
        self.assertIn("jaywalk", capabilities["scenario_ids"])
        self.assertIn("jaywalk_debug", capabilities["scenario_preset_ids"])

    def test_profile_resolution_snapshot(self):
        resolved = resolve_env_profiles(
            EnvConfig(
                map_name="Town01",
                render_mode="rgb_array",
                action_profile_id="discrete13_v1",
                action_mode="discrete",
                reward_profile_id="carl_safety_v1",
                reward_mode="carl",
            )
        )

        self.assertEqual(resolved["action"]["action_profile_id"], "discrete13_v1")
        self.assertEqual(resolved["reward"]["reward_profile_id"], "carl_safety_v1")


class ResetBuilderTests(unittest.TestCase):
    def test_random_navigation_options_include_reset_mask(self):
        options = build_random_navigation_options(
            RandomNavigationReset(num_vehicles=7, route_dist_range=(40, 80)),
            reset_mask=[True, False, True],
        )

        self.assertEqual(options["scene"], "rdm")
        self.assertEqual(options["num_vehicles"], 7)
        self.assertEqual(options["route_dist_range"], [40, 80])
        self.assertTrue(options["traffic_enabled"])
        self.assertTrue(
            np.array_equal(options["reset_mask"], np.array([True, False, True]))
        )

    def test_random_navigation_difficulty_preset_expands_runtime_options(self):
        options = build_random_navigation_options(
            RandomNavigationReset(difficulty_preset_id="no_traffic")
        )

        self.assertEqual(options["difficulty_preset_id"], "no_traffic")
        self.assertEqual(options["num_vehicles"], 0)
        self.assertFalse(options["traffic_enabled"])
        self.assertEqual(options["route_dist_range"], [30, 80])
        self.assertEqual(options["speed_profile"], "medium")
        self.assertAlmostEqual(options["ego_target_speed"], 30.0 / 3.6)
        self.assertAlmostEqual(options["vehicle_target_speed"], 30.0 / 3.6)

    def test_random_navigation_axis_overrides_take_precedence_over_preset(self):
        options = build_random_navigation_options(
            RandomNavigationReset(
                difficulty_preset_id="hard",
                route_extent="short",
                traffic_density="none",
                speed_profile="slow",
            )
        )

        self.assertEqual(options["difficulty_preset_id"], "hard")
        self.assertEqual(options["route_extent"], "short")
        self.assertEqual(options["traffic_density"], "none")
        self.assertEqual(options["speed_profile"], "slow")
        self.assertEqual(options["route_dist_range"], [30, 80])
        self.assertEqual(options["num_vehicles"], 0)
        self.assertFalse(options["traffic_enabled"])
        self.assertAlmostEqual(options["ego_target_speed"], 20.0 / 3.6)
        self.assertAlmostEqual(options["vehicle_target_speed"], 20.0 / 3.6)

    def test_random_navigation_difficulty_preset_resolves_runtime_values(self):
        options = build_random_navigation_options(
            RandomNavigationReset(difficulty_preset_id="medium")
        )

        self.assertEqual(options["difficulty_preset_id"], "medium")
        self.assertEqual(options["route_extent"], "medium")
        self.assertEqual(options["traffic_density"], "medium")
        self.assertEqual(options["speed_profile"], "medium")
        self.assertEqual(options["num_vehicles"], 16)
        self.assertEqual(options["num_vehicles_near_ego"], 4)
        self.assertEqual(options["route_dist_range"], [40, 100])
        self.assertEqual(options["traffic_role_profile"], "mix")
        self.assertEqual(options["guaranteed_candidate_role"], "mix")
        self.assertAlmostEqual(options["ego_target_speed"], 30.0 / 3.6)
        self.assertAlmostEqual(options["vehicle_target_speed"], 30.0 / 3.6)

    def test_random_navigation_options_include_explicit_subseeds(self):
        options = build_random_navigation_options(
            RandomNavigationReset(
                num_vehicles=7,
                route_dist_range=(40, 80),
                scene_seed=11,
                route_seed=22,
                traffic_seed=33,
                scenario_seed=44,
            )
        )

        self.assertEqual(options["scene_seed"], 11)
        self.assertEqual(options["route_seed"], 22)
        self.assertEqual(options["traffic_seed"], 33)
        self.assertEqual(options["scenario_seed"], 44)

    def test_random_navigation_defaults_use_medium_like_vehicle_count_without_legacy_override(
        self,
    ):
        options = build_random_navigation_options(RandomNavigationReset())

        self.assertEqual(options["num_vehicles"], 16)
        self.assertEqual(options["num_vehicles_near_ego"], 4)
        self.assertTrue(options["traffic_enabled"])

    def test_random_navigation_allows_explicit_near_ego_role_schema(self):
        options = build_random_navigation_options(
            RandomNavigationReset(
                difficulty_preset_id="hard",
                num_vehicles_near_ego=5,
                traffic_role_profile="rear",
                guaranteed_candidate_role="cross_path",
            )
        )

        self.assertEqual(options["num_vehicles_near_ego"], 5)
        self.assertEqual(options["traffic_role_profile"], "rear")
        self.assertEqual(options["guaranteed_candidate_role"], "cross_path")

    def test_authored_scene_options_include_variation_seed(self):
        options = build_authored_scene_options(
            AuthoredSceneReset(
                config_file="assets/scenes/jaywalk-01.01.json",
                variation_enabled=True,
                variation_seed=123,
            )
        )

        self.assertEqual(options["config_file"], "assets/scenes/jaywalk-01.01.json")
        self.assertTrue(options["variation_enabled"])
        self.assertEqual(options["variation_seed"], 123)

    def test_scenario_preset_options_expand_runtime_options(self):
        options = build_scenario_preset_options(
            ScenarioPresetReset(
                preset_id="jaywalk_debug",
                overrides={"anchor_x": 11, "anchor_y": 13},
            )
        )

        self.assertEqual(options["scene"], "jaywalk")
        self.assertEqual(options["anchor_x"], 11)
        self.assertEqual(options["anchor_y"], 13)

    def test_scenario_config_options_include_parameters(self):
        options = build_scenario_config_options(
            ScenarioConfigReset(
                scenario_id="lead_brake",
                level=2,
                parameters={"ego_speed": 5.0},
            ),
            reset_mask=[False, True],
        )

        self.assertEqual(options["scene"], "lead_brake")
        self.assertEqual(options["level"], 2)
        self.assertEqual(options["ego_speed"], 5.0)
        self.assertTrue(np.array_equal(options["reset_mask"], np.array([False, True])))

    def test_loaded_scenario_config_options_use_public_builder(self):
        options = build_scenario_options_from_config(
            {
                "scenario_id": "jaywalk",
                "level": 2,
                "anchor": {"x": 10, "y": 12},
                "parameters": {"ego_speed": 8.0},
            },
            overrides={"cross_delay": 1.5, "anchor_x": 14, "reset_mask": [True]},
        )

        self.assertEqual(options["scene"], "jaywalk")
        self.assertEqual(options["level"], 2)
        self.assertEqual(options["anchor_x"], 14)
        self.assertEqual(options["anchor_y"], 12)
        self.assertEqual(options["ego_speed"], 8.0)
        self.assertEqual(options["cross_delay"], 1.5)
        self.assertTrue(np.array_equal(options["reset_mask"], np.array([True])))


class ProfileRegistryTests(unittest.TestCase):
    def test_get_profile_specs(self):
        self.assertEqual(get_difficulty_spec("medium").traffic_density, "medium")
        self.assertEqual(get_difficulty_spec("medium").route_extent, "medium")
        self.assertEqual(
            get_action_profile_spec("discrete9_v1").action_mode, "discrete"
        )
        self.assertEqual(get_route_extent_spec("large").route_dist_range, (50, 130))
        self.assertEqual(get_traffic_density_spec("dense").num_vehicles, 25)
        self.assertAlmostEqual(
            get_speed_profile_spec("slow").ego_target_speed, 20.0 / 3.6
        )
        self.assertEqual(get_reward_profile_spec("carl_base_v1").family, "carl")


class MakeEnvCompatibilityTests(unittest.TestCase):
    def test_make_env_accepts_public_run_config(self):
        envs = make_env(
            RunConfig(
                env=EnvConfig(render_mode="rgb_array", map_name="Town01"),
                num_envs=1,
                capture_video=False,
            )
        )
        try:
            self.assertEqual(envs.single_action_space.n, 9)
        finally:
            envs.close()

    def test_make_env_accepts_id_based_profile_config(self):
        envs = make_env(
            RunConfig(
                env=EnvConfig(
                    render_mode="rgb_array",
                    map_name="Town01",
                    action_mode="continuous",
                    action_profile_id="continuous_gsb_v1",
                    reward_mode="carl",
                    reward_profile_id="carl_base_v1",
                ),
                num_envs=1,
                capture_video=False,
            )
        )
        try:
            self.assertEqual(envs.single_action_space.shape, (3,))
        finally:
            envs.close()

    def test_discrete30_v1_profile_values_symmetry_and_action_space(self):
        spec = get_action_profile_spec("discrete30_v1")
        self.assertEqual(spec.action_mode, "discrete")
        actions = spec.discrete_actions
        self.assertEqual(len(actions), 30)
        self.assertEqual(len(set(actions)), 30)

        expected = {
            (0.0, 0.0, 1.0),
            *[(0.7, s, 0.0) for s in (-0.5, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5)],
            *[
                (0.3, s, 0.0)
                for s in (-0.7, -0.5, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5, 0.7)
            ],
            *[(0.0, s, 0.0) for s in (-1.0, -0.6, -0.3, -0.1, 0.0, 0.1, 0.3, 0.6, 1.0)],
        }
        self.assertEqual(set(actions), expected)

        # Left/right symmetry in steer.
        action_set = set(actions)
        for gas, steer, brake in actions:
            self.assertIn((gas, -steer if steer != 0.0 else 0.0, brake), action_set)
            self.assertGreaterEqual(gas, 0.0)
            self.assertLessEqual(gas, 1.0)
            self.assertGreaterEqual(steer, -1.0)
            self.assertLessEqual(steer, 1.0)
            self.assertGreaterEqual(brake, 0.0)
            self.assertLessEqual(brake, 1.0)

        # Existing profiles remain unchanged.
        self.assertEqual(
            len(get_action_profile_spec("discrete9_v1").discrete_actions), 9
        )
        self.assertEqual(
            len(get_action_profile_spec("discrete13_v1").discrete_actions), 13
        )
        self.assertEqual(
            get_action_profile_spec("continuous_gsb_v1").action_mode, "continuous"
        )

    def test_make_env_supports_discrete30_v1(self):
        envs = make_env(
            RunConfig(
                env=EnvConfig(
                    render_mode="rgb_array",
                    map_name="Town01",
                    action_mode="discrete",
                    action_profile_id="discrete30_v1",
                    scene_library_enabled=False,
                ),
                num_envs=1,
                capture_video=False,
            )
        )
        try:
            self.assertEqual(envs.single_action_space.n, 30)
            envs.reset(seed=0, options={"scene": "lead_brake", "level": 1})
            _, _, _, _, _ = envs.step(np.array([0], dtype=np.int64))
            _, _, _, _, _ = envs.step(np.array([15], dtype=np.int64))
        finally:
            envs.close()

    def test_make_env_accepts_legacy_debug_wrapper(self):
        envs = make_env(
            ArgsCarlaBEV(
                env=LegacyEnvConfig(render_mode="rgb_array", map_name="Town01"),
                logging=LoggerConfig(enabled=False),
            )
        )
        try:
            self.assertEqual(envs.single_action_space.n, 9)
        finally:
            envs.close()


if __name__ == "__main__":
    unittest.main()
