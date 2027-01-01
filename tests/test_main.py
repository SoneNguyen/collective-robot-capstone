"""Tests for CLI wiring, replanning, and navigation-loop state transitions."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import numpy as np
import pygame

import src.config as config
import src.main as main

QUIT = SimpleNamespace(type=pygame.QUIT)


def _mock_world(collides: bool = False) -> Mock:
    world = Mock()
    world.start_pose = (1.0, 1.0, 0.0)
    world.goal_xy = (1.9, 1.1)
    world.r_cell = 0.2
    world.check_collision.return_value = collides
    world.cast_rays.return_value = (np.array([], dtype=np.float64), [])
    world.get_wall_grid.return_value = np.full(
        (config.GRID_HEIGHT, config.GRID_WIDTH),
        config.CELL_UNKNOWN,
        dtype=np.int8,
    )
    return world


def _mock_mapper(*inflated_grids: np.ndarray) -> Mock:
    mapper = Mock()
    mapper.get_grid.return_value = inflated_grids[0]
    if len(inflated_grids) == 1:
        mapper.inflate.return_value = inflated_grids[0]
    else:
        mapper.inflate.side_effect = list(inflated_grids)
    return mapper


def _run_main(
    world: Mock,
    events: list[list[SimpleNamespace]],
    plan_side_effect,
    mapper: Mock | None = None,
    robot_factory=None,
    noise_preset: str = config.DEFAULT_PRESET,
) -> tuple[Mock, Mock]:
    """Run main.main() with mocked I/O; return (renderer, plan_path mock)."""
    renderer = Mock()
    patches = [
        patch.object(
            sys,
            "argv",
            ["main.py", "--seed", "1", "--noise", noise_preset],
        ),
        patch.object(main, "World", return_value=world),
        patch.object(main, "Renderer", return_value=renderer),
        patch.object(main.pygame.event, "get", side_effect=events),
        patch.object(main.pygame.time, "Clock", return_value=Mock()),
    ]
    if mapper is not None:
        patches.append(
            patch.object(main, "OccupancyMapper", return_value=mapper)
        )
    if robot_factory is not None:
        patches.append(patch.object(main, "Robot", side_effect=robot_factory))

    plan_patch = patch.object(main, "plan_path", side_effect=plan_side_effect)
    with plan_patch as mock_plan:
        for p in patches:
            p.start()
        try:
            main.main()
        finally:
            for p in reversed(patches):
                p.stop()
    return renderer, mock_plan


def _statuses(renderer: Mock) -> list[str]:
    return [c.kwargs["status_note"] for c in renderer.draw.call_args_list]


class MainTests(unittest.TestCase):
    """Check how the main loop handles paths, terminal states, and resets."""

    def test_path_intersects_c_obs_checks_only_remaining_waypoints(
        self,
    ) -> None:
        """Ignore passed waypoints and clamp out-of-range active indices."""
        grid = np.full((10, 10), config.CELL_FREE, dtype=np.int8)
        grid[2, 2] = config.CELL_OCCUPIED
        path = [(0.1, 0.1), (0.5, 0.5), (0.9, 0.9)]

        self.assertFalse(main.path_intersects_c_obs([], 0, grid, 0.2))
        self.assertTrue(main.path_intersects_c_obs(path, 0, grid, 0.2))
        self.assertTrue(main.path_intersects_c_obs(path, 1, grid, 0.2))
        self.assertFalse(main.path_intersects_c_obs(path, 2, grid, 0.2))
        self.assertFalse(main.path_intersects_c_obs(path, 99, grid, 0.2))

    def test_path_intersects_c_obs_flags_out_of_bounds_waypoint(self) -> None:
        """Treat an active waypoint outside the occupancy grid as blocked."""
        grid = np.full((10, 10), config.CELL_FREE, dtype=np.int8)

        self.assertTrue(
            main.path_intersects_c_obs([(-0.1, 0.5)], 0, grid, 0.2)
        )

    def test_mapper_is_seeded_with_wall_prior_and_updated_from_est_pose(
        self,
    ) -> None:
        """Pass the static-wall prior and estimated-pose scan to the mapper."""
        world = _mock_world()
        grid = np.full((10, 10), config.CELL_FREE, dtype=np.int8)
        mapper = _mock_mapper(grid)

        with patch.object(
            main, "OccupancyMapper", return_value=mapper
        ) as mapper_cls:
            renderer = Mock()
            with (
                patch.object(sys, "argv", ["main.py"]),
                patch.object(main, "World", return_value=world),
                patch.object(main, "Renderer", return_value=renderer),
                patch.object(main, "plan_path", return_value=None),
                patch.object(main.pygame.event, "get", return_value=[QUIT]),
                patch.object(main.pygame.time, "Clock", return_value=Mock()),
            ):
                main.main()

        mapper_cls.assert_called_once()
        np.testing.assert_array_equal(
            mapper_cls.call_args.kwargs["initial_grid"],
            world.get_wall_grid.return_value,
        )
        pose_arg, ranges_arg = mapper.update.call_args.args
        self.assertEqual(pose_arg, world.start_pose)
        self.assertIs(ranges_arg, world.cast_rays.return_value[0])

    def test_main_runs_one_frame_and_closes_renderer_on_quit(self) -> None:
        """Render one navigation tick, then close the renderer after quit."""
        world = _mock_world()
        renderer, _ = _run_main(world, [[QUIT]], [[(1.1, 1.1), (1.7, 1.1)]])

        renderer.draw.assert_called_once()
        renderer.close.assert_called_once_with()
        self.assertEqual(_statuses(renderer), [main.STATUS_NAVIGATING])

    def test_main_immediately_replans_when_remaining_path_hits_c_obs(
        self,
    ) -> None:
        """Replan next tick when an active waypoint becomes blocked."""
        clear = np.full((10, 10), config.CELL_FREE, dtype=np.int8)
        blocked = clear.copy()
        blocked[5, 7] = config.CELL_OCCUPIED
        initial_path = [(1.1, 1.1), (1.5, 1.1), (1.9, 1.1)]
        detour_path = [(1.1, 1.1), (1.5, 1.3), (1.9, 1.1)]

        renderer, mock_plan = _run_main(
            _mock_world(),
            [[], [QUIT]],
            [initial_path, detour_path],
            mapper=_mock_mapper(clear, clear, blocked),
        )

        self.assertEqual(mock_plan.call_count, 2)
        self.assertEqual(renderer.draw.call_args.kwargs["path"], detour_path)
        self.assertEqual(
            _statuses(renderer),
            [main.STATUS_NAVIGATING, main.STATUS_REPLANNING],
        )

    def test_main_halts_with_no_path_when_blocked_and_no_detour(self) -> None:
        """Clear the path and stop the timer when no detour can be planned."""
        clear = np.full((10, 10), config.CELL_FREE, dtype=np.int8)
        blocked = clear.copy()
        blocked[5, 7] = config.CELL_OCCUPIED
        initial_path = [(1.1, 1.1), (1.5, 1.1), (1.9, 1.1)]

        renderer, _ = _run_main(
            _mock_world(),
            [[], [QUIT]],
            [initial_path, None],
            mapper=_mock_mapper(clear, clear, blocked),
        )

        self.assertEqual(renderer.draw.call_args.kwargs["path"], [])
        self.assertEqual(_statuses(renderer)[-1], main.STATUS_NO_PATH)
        elapsed = [
            call.kwargs["elapsed_seconds"]
            for call in renderer.draw.call_args_list
        ]
        self.assertEqual(elapsed, [0.05, 0.05])

    def test_stuck_state_latches_instead_of_oscillating(self) -> None:
        """Keep reporting STUCK after consecutive rejected motion steps."""
        grid = np.full(
            (config.GRID_HEIGHT, config.GRID_WIDTH),
            config.CELL_FREE,
            dtype=np.int8,
        )
        far_path = [(1.1, 1.1), (9.9, 1.1)]
        num_ticks = main.MAX_STUCK_TICKS + 10

        renderer, _ = _run_main(
            _mock_world(collides=True),
            [[]] * (num_ticks - 1) + [[QUIT]],
            lambda *_: far_path,
            mapper=_mock_mapper(grid),
        )

        statuses = _statuses(renderer)
        first_stuck = statuses.index(main.STATUS_STUCK)
        self.assertTrue(
            all(s == main.STATUS_STUCK for s in statuses[first_stuck:])
        )
        self.assertEqual(first_stuck, main.MAX_STUCK_TICKS)

    def test_goal_reached_uses_estimated_pose_only(self) -> None:
        """Stop at the estimated goal even when the true pose has drifted."""
        grid = np.full((10, 10), config.CELL_FREE, dtype=np.int8)
        robot = Mock()
        robot.est_pose = (1.0, 1.0, 0.0)
        robot.true_pose = (5.0, 5.0, 0.0)  # 5.7 m drift from belief
        robot.step.return_value = True

        renderer, _ = _run_main(
            _mock_world(),
            [[], [QUIT]],
            [[(1.0, 1.0)]],
            mapper=_mock_mapper(grid),
            robot_factory=lambda **_: robot,
        )

        self.assertEqual(_statuses(renderer)[-1], main.STATUS_GOAL_REACHED)
        robot.step.assert_called_with(0.0, 0.0, config.DT, ANY)
        elapsed = [
            call.kwargs["elapsed_seconds"]
            for call in renderer.draw.call_args_list
        ]
        self.assertEqual(elapsed, [0.05, 0.05])

    def test_r_key_resets_robot_mapper_path_and_stuck_latch(self) -> None:
        """Restore the robot and mapper, clear the path, and unlatch STUCK."""
        grid = np.full((10, 10), config.CELL_FREE, dtype=np.int8)
        world = _mock_world(collides=True)
        mapper = _mock_mapper(grid)
        robots: list[Mock] = []

        def robot_factory(**kwargs) -> Mock:
            robot = Mock()
            robot.est_pose = kwargs["start_position"]
            robot.true_pose = kwargs["start_position"]
            robot.step.return_value = False
            robots.append(robot)
            return robot

        reset = SimpleNamespace(type=pygame.KEYDOWN, key=pygame.K_r)
        stuck_ticks = main.MAX_STUCK_TICKS + 2
        renderer, mock_plan = _run_main(
            world,
            [[]] * stuck_ticks + [[reset, QUIT]],
            lambda *_: [(1.1, 1.1), (1.9, 1.1)],
            mapper=mapper,
            robot_factory=robot_factory,
        )

        self.assertEqual(len(robots), 2)
        mapper.reset.assert_called_once_with()
        self.assertEqual(_statuses(renderer)[-2], main.STATUS_STUCK)
        self.assertEqual(_statuses(renderer)[-1], main.STATUS_NAVIGATING)
        self.assertGreaterEqual(mock_plan.call_count, 2)

    def test_noise_preset_is_applied_on_start_and_reset(self) -> None:
        """Pass the selected preset and seed to new and reset robots."""
        world = _mock_world()
        robots: list[Mock] = []
        robot_args: list[dict[str, object]] = []

        def robot_factory(**kwargs) -> Mock:
            robot_args.append(kwargs)
            robot = Mock()
            robot.est_pose = kwargs["start_position"]
            robot.true_pose = kwargs["start_position"]
            robot.step.return_value = True
            robots.append(robot)
            return robot

        reset = SimpleNamespace(type=pygame.KEYDOWN, key=pygame.K_r)
        renderer, _ = _run_main(
            world,
            [[reset, QUIT]],
            [[(1.1, 1.1), (1.9, 1.1)]],
            mapper=_mock_mapper(
                np.full((10, 10), config.CELL_FREE, dtype=np.int8)
            ),
            robot_factory=robot_factory,
            noise_preset="high",
        )

        preset = config.ENC_NOISE_PRESETS["HIGH"]
        self.assertEqual(len(robots), 2)
        self.assertEqual(
            renderer.draw.call_args.kwargs["noise_preset"], "HIGH"
        )
        for kwargs in robot_args:
            self.assertEqual(kwargs["start_position"], world.start_pose)
            self.assertEqual(kwargs["seed"], 1)
            self.assertEqual(
                kwargs["encoder_noise_sigma_rel"], preset["sigma_rel"]
            )
            self.assertEqual(kwargs["encoder_bias_left"], preset["bias_left"])
            self.assertEqual(
                kwargs["encoder_bias_right"], preset["bias_right"]
            )

    def test_elapsed_time_resets_with_robot(self) -> None:
        """Restart the elapsed-time counter on the same tick as an R reset."""
        grid = np.full((10, 10), config.CELL_FREE, dtype=np.int8)
        reset = SimpleNamespace(type=pygame.KEYDOWN, key=pygame.K_r)

        renderer, _ = _run_main(
            _mock_world(),
            [[], [reset], [QUIT]],
            lambda *_: [(1.1, 1.1), (1.9, 1.1)],
            mapper=_mock_mapper(grid),
        )

        elapsed = [
            call.kwargs["elapsed_seconds"]
            for call in renderer.draw.call_args_list
        ]
        self.assertEqual(
            [round(value, 2) for value in elapsed],
            [0.05, 0.05, 0.1],
        )


if __name__ == "__main__":
    unittest.main()
