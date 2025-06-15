import numpy as np
import pandas as pd

from datetime import timedelta

from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator
from baseline.aggregated_features_baseline.util import convertSecondsToTimeUnit

class Log1PTransformator(Calculator):
    """
    log1p-Transforms the feature vector
    """
    def __init__(
        self,
        calculator: Calculator,
    ):
        self.calculator = calculator

    @property
    def features_size(self) -> int:
        return self.calculator.features_size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        features = self.calculator.compute_features(events=events)
        if features is None:
            return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        transformed_features = np.log1p(features)

        return transformed_features
