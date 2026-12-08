"""Unit tests for the models (no ROS needed):  python3 -m pytest test/"""

import math
from pathlib import Path

import numpy as np
import pytest
from warehouse_lab.models import (
    BeamModel,
    BestPoseLocalizer,
    GridCandidates,
    GridSummary,
    LidarConfig,
    OdometryMotionModel,
    OdometryReading,
    PatrolRoute,
    Pose2D,
    RandomCandidates,
    RouteFollower,
    SimulatedLidar,
    VelocityCommand,
    VelocityMotionModel,
    WarehouseMap,
)

MAP_YAML = (
    Path(__file__).resolve().parents[2]
    / "warehouse_description"
    / "config"
    / "warehouse.yaml"
)


@pytest.fixture
def world() -> WarehouseMap:
    return WarehouseMap.from_yaml(MAP_YAML)


def test_ray_cast_hits_the_east_wall(world):
    # robot in the south corridor looking east: the east wall's inner face is at x = 9.9
    z = world.ray_cast(Pose2D(1.5, 1.2, 0.0), np.array([0.0]), 20.0)
    assert z[0] == pytest.approx(9.9 - 1.5)


def test_ray_cast_hits_a_shelf_and_respects_max_range(world):
    z = world.ray_cast(
        Pose2D(5.0, 1.2, math.pi / 2), np.array([0.0]), 20.0
    )  # looking north at shelf_1
    assert z[0] == pytest.approx(2.1 - 1.2)
    assert world.ray_cast(Pose2D(1.5, 1.2, 0.0), np.array([0.0]), 3.0)[
        0
    ] == pytest.approx(3.0)


def test_beam_model_prefers_the_true_pose(world):
    true_pose = Pose2D(1.5, 1.2, 0.3)
    scan = SimulatedLidar(
        world, LidarConfig(num_beams=9, fov_deg=180, noise_std=0.02)
    ).measure(true_pose, np.random.default_rng(0))
    model = BeamModel(world)
    assert model.log_likelihood(scan, true_pose) > model.log_likelihood(
        scan, true_pose.offset(0.3, 0.0, 0.0)
    )
    assert model.log_likelihood(scan, true_pose) > model.log_likelihood(
        scan, true_pose.offset(0.0, 0.0, 0.2)
    )


def test_velocity_model_drives_a_quarter_circle():
    end = VelocityMotionModel().predict(
        Pose2D(0, 0, 0), VelocityCommand(v=1.0, w=1.0, dt=math.pi / 2)
    )
    assert (end.x, end.y, end.theta) == pytest.approx((1.0, 1.0, math.pi / 2))


def test_odometry_model_repeats_the_odometry_motion_from_another_start():
    u = OdometryReading(Pose2D(0, 0, 0), Pose2D(1, 1, math.pi / 2))
    end = OdometryMotionModel().predict(
        Pose2D(5, 5, math.pi / 2), u
    )  # same motion, rotated by 90 deg
    assert (end.x, end.y, end.theta) == pytest.approx((4.0, 6.0, math.pi))


def test_noisy_samples_spread_around_the_prediction():
    rng = np.random.default_rng(1)
    model = VelocityMotionModel()
    u = VelocityCommand(0.5, 0.2, 2.0)
    samples = [model.sample(Pose2D(), u, rng) for _ in range(2000)]
    mean_x = np.mean([s.x for s in samples])
    assert mean_x == pytest.approx(model.predict(Pose2D(), u).x, abs=0.02)
    assert np.std([s.x for s in samples]) > 0.01


def test_localizer_picks_the_true_pose_among_candidates(world):
    true_pose = Pose2D(3.0, 1.2, 0.0)
    scan = SimulatedLidar(
        world, LidarConfig(num_beams=9, fov_deg=270, noise_std=0.02)
    ).measure(true_pose, np.random.default_rng(2))
    candidates = [
        true_pose.offset(0.2, 0.1, 0.0),
        true_pose,
        true_pose.offset(-0.1, 0.0, 0.1),
    ]
    hyps = BestPoseLocalizer(BeamModel(world)).evaluate(scan, candidates)
    assert BestPoseLocalizer.best(hyps).pose == true_pose
    assert sum(h.probability for h in hyps) == pytest.approx(1.0)


def test_random_candidates_keep_the_centre_first():
    cands = RandomCandidates(count=3).generate(
        Pose2D(1, 2, 0), np.random.default_rng(0)
    )
    assert len(cands) == 3 and cands[0] == Pose2D(1, 2, 0)


def test_route_follower_drives_one_lap_back_to_the_start():
    pose, follower, model = (
        Pose2D(1.5, 1.2, 0.0),
        RouteFollower(PatrolRoute.laps(1)),
        VelocityMotionModel(),
    )
    while not follower.finished:
        pose = model.predict(pose, follower.command(0.05))
    assert (
        pose.distance_to(Pose2D(1.5, 1.2, 0.0)) < 0.15
        and pose.heading_error_to(Pose2D(1.5, 1.2, 0.0)) < 0.1
    )


def test_grid_summary_finds_the_true_cell_and_shows_every_hypothesis(world):
    truth = Pose2D(1.5, 1.2, 0.0)
    scan = SimulatedLidar(world, LidarConfig(9, 270.0)).measure(
        truth, np.random.default_rng(0)
    )
    grid = GridCandidates(5, 0.10)
    hyps = BestPoseLocalizer(BeamModel(world)).evaluate(
        scan, grid.generate(truth.offset(0.1, -0.1, 0.0), np.random.default_rng())
    )
    summary = GridSummary(hyps, grid)
    best = summary.top(3)
    assert [r.rank for r in best] == [1, 2, 3]
    assert best[0].hypothesis.pose.distance_to(truth) < 0.01
    assert (
        abs(sum(summary.cells().values()) - 1.0) < 1e-9 and len(summary.cells()) == 25
    )
    assert len(summary.table().splitlines()) == 2 + 5  # header, heading titles, 5 rows
