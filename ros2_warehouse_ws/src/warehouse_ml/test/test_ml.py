"""Tests for the ML part (no ROS):  python3 -m pytest src/warehouse_ml/test"""

from pathlib import Path

import numpy as np
from warehouse_lab.models import (
    BeamModel,
    GridCandidates,
    LidarConfig,
    Pose2D,
    SimulatedLidar,
    WarehouseMap,
)
from warehouse_ml.comparison import (
    ClosedLoopDrive,
    DriveSettings,
    FixedGridSize,
    LearnedGridSize,
)
from warehouse_ml.dataset import GridDatasetFile, GridDatasetGenerator
from warehouse_ml.features import GridFeatures
from warehouse_ml.recommender import GridRecommender
from warehouse_ml.trainer import GridModelTrainer

SRC = Path(__file__).resolve().parents[2]
WORLD = WarehouseMap.from_yaml(
    SRC / "warehouse_description" / "config" / "warehouse.yaml"
)


def test_grid_candidates_size_and_centre_first():
    cands = GridCandidates(5).generate(Pose2D(2, 2, 0), np.random.default_rng())
    assert len(cands) == 5 * 5 * 3 and cands[0] == Pose2D(2, 2, 0)


def test_fit_feature_is_worse_when_the_estimate_is_off():
    truth = Pose2D(1.5, 1.2, 0.0)
    scan = SimulatedLidar(WORLD, LidarConfig(9, 270.0)).measure(
        truth, np.random.default_rng(0)
    )
    f = GridFeatures(BeamModel(WORLD))
    assert (
        f.compute(scan, truth, 0.0, 0.0)[-1]
        > f.compute(scan, truth.offset(0.3, 0.0, 0.0), 0.0, 0.0)[-1]
    )


def test_dataset_round_trip_and_training(tmp_path):
    x, y = GridDatasetGenerator(WORLD, seed=1).generate(150)
    assert x.shape[1] == len(GridFeatures.names()) and set(y) <= {0, 1, 2}
    GridDatasetFile.save(tmp_path / "d.csv", x, y)
    x2, y2 = GridDatasetFile.load(tmp_path / "d.csv")
    assert np.allclose(x, x2, rtol=1e-4) and (y == y2).all()


def test_shipped_dataset_trains_a_useful_model(tmp_path):
    x, y = GridDatasetFile.load(SRC / "warehouse_ml" / "data" / "grid_dataset.csv")
    trainer = GridModelTrainer()
    report = trainer.train(x, y)
    assert report.test_accuracy > 0.75
    trainer.save(tmp_path / "m.joblib")
    assert GridRecommender(tmp_path / "m.joblib").recommend(x[0]) in (3, 7, 11)


def test_ml_grid_is_cheaper_than_11x11_and_better_than_3x3(tmp_path):
    trainer = GridModelTrainer()
    trainer.train(
        *GridDatasetFile.load(SRC / "warehouse_ml" / "data" / "grid_dataset.csv")
    )
    trainer.save(tmp_path / "m.joblib")
    drive = ClosedLoopDrive(WORLD, DriveSettings())
    small, large = (
        drive.run(FixedGridSize(3), seed=0),
        drive.run(FixedGridSize(11), seed=0),
    )
    ml = drive.run(
        LearnedGridSize(
            GridRecommender(tmp_path / "m.joblib"), GridFeatures(BeamModel(WORLD))
        ),
        seed=0,
    )
    assert ml.candidates < 0.25 * large.candidates
    assert np.mean(ml.errors) < np.mean(small.errors)
