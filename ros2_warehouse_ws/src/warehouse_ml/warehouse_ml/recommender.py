"""Load a trained model file and ask it for a grid size."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .features import GridFeatures


class GridRecommender:
    def __init__(self, model_path: Path) -> None:
        saved = joblib.load(model_path)
        if saved["features"] != GridFeatures.names():
            raise ValueError(
                f"{model_path} was trained on different features; retrain it"
            )
        self.model, self.sizes = saved["model"], tuple(saved["sizes"])

    def recommend(self, features: np.ndarray) -> int:
        """The recommended grid size (3, 5, 7, ...)."""
        return self.sizes[int(self.model.predict(features.reshape(1, -1))[0])]
