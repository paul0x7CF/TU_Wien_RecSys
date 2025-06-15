import numpy as np
import pandas as pd

from datetime import timedelta

from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator
from baseline.aggregated_features_baseline.util import convertSecondsToTimeUnit

class InverseTransformator(Calculator):
    """
    Transforms the feature vector by taking the inverse "1/(1+value)"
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

        transformed_features = 1.0 / (1.0 + features)
        transformed_features = transformed_features.astype(EMBEDDINGS_DTYPE)

        return transformed_features
