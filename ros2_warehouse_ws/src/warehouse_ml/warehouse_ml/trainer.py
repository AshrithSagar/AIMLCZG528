"""
Train the grid-size classifier, check it, save it.

    ros2 run warehouse_ml train_grid_model                                  # uses the dataset shipped in data/
    ros2 run warehouse_ml train_grid_model --data grid_dataset.csv --out ~/grid_model.joblib

A decision tree: small, fast, and you can print it and read the rules it learnt.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

from .dataset import GridChoice, GridDatasetFile
from .features import GridFeatures


@dataclass
class TrainingReport:
    train_accuracy: float
    test_accuracy: float
    confusion: np.ndarray  # rows: true class, columns: predicted class
    importances: dict[str, float]
    rules: str

    def __str__(self) -> str:
        sizes = [f"{s}x{s}" for s in GridChoice().sizes]
        conf = "\n".join(
            f"  true {sizes[i]:>4}: " + "  ".join(f"{v:5d}" for v in row)
            for i, row in enumerate(self.confusion)
        )
        top = sorted(self.importances.items(), key=lambda kv: -kv[1])[:5]
        return (
            f"accuracy: train {self.train_accuracy:.2f}, test {self.test_accuracy:.2f}\n"
            f"confusion matrix (columns: predicted {' '.join(sizes)}):\n{conf}\n"
            f"most useful features: {', '.join(f'{k} {v:.2f}' for k, v in top)}\n"
            f"the rules it learnt:\n{self.rules}"
        )


class GridModelTrainer:
    def __init__(self, max_depth: int = 3, seed: int = 0) -> None:
        self.model = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
        self.seed = seed

    def train(self, x: np.ndarray, y: np.ndarray) -> TrainingReport:
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=self.seed, stratify=y
        )
        self.model.fit(x_train, y_train)
        names = GridFeatures.names()
        return TrainingReport(
            train_accuracy=accuracy_score(y_train, self.model.predict(x_train)),
            test_accuracy=accuracy_score(y_test, self.model.predict(x_test)),
            confusion=confusion_matrix(
                y_test,
                self.model.predict(x_test),
                labels=range(len(GridChoice().sizes)),
            ),
            importances=dict(zip(names, self.model.feature_importances_, strict=True)),
            rules=export_text(self.model, feature_names=names),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "features": GridFeatures.names(),
                "sizes": GridChoice().sizes,
            },
            path,
        )


class GridModelFile:
    """Where the model file lives, and making sure there is one (trained from a dataset if missing)."""

    DEFAULT = Path.home() / ".ros" / "warehouse_ml" / "grid_model.joblib"

    @staticmethod
    def shipped_dataset() -> Path:
        """The dataset that ships with the package (data/grid_dataset.csv)."""
        try:
            from ament_index_python.packages import get_package_share_directory

            return (
                Path(get_package_share_directory("warehouse_ml"))
                / "data"
                / "grid_dataset.csv"
            )
        except (
            ImportError,
            LookupError,
        ):  # not built / not sourced: use the source tree
            return Path(__file__).resolve().parents[1] / "data" / "grid_dataset.csv"

    @classmethod
    def ensure(cls, path: Path, dataset: Path | None = None) -> TrainingReport | None:
        """Train and save a model at `path` if there is none yet; returns the report if it trained one."""
        if path.exists():
            return None
        trainer = GridModelTrainer()
        report = trainer.train(*GridDatasetFile.load(dataset or cls.shipped_dataset()))
        trainer.save(path)
        return report


class TrainModelApp:
    DEFAULT_MODEL = GridModelFile.DEFAULT

    @staticmethod
    def default_dataset() -> Path:
        return GridModelFile.shipped_dataset()

    @classmethod
    def main(cls) -> None:
        parser = argparse.ArgumentParser(description="Train the grid-size classifier.")
        parser.add_argument(
            "--data", type=Path, default=None, help="CSV from generate_grid_dataset"
        )
        parser.add_argument("--out", type=Path, default=cls.DEFAULT_MODEL)
        parser.add_argument("--max-depth", type=int, default=3)
        args = parser.parse_args()
        x, y = GridDatasetFile.load(args.data or cls.default_dataset())
        trainer = GridModelTrainer(args.max_depth)
        print(trainer.train(x, y))
        trainer.save(args.out)
        print(f"saved the model to {args.out}")
