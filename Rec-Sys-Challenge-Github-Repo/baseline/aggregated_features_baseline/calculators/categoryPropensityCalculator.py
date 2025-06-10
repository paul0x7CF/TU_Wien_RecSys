import numpy as np
import pandas as pd

from datetime import timedelta

from baseline.aggregated_features_baseline.data_service import DataService
from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator

from baseline.aggregated_features_baseline.calculators import Calculator

class CategoryPropensityCalculator(Calculator):
    """
    For each users events get the top X categories they purchased from in the last Y days
    """
    def __init__(
        self,
        max_date: pd.Timestamp,
        window_days: int = 14,
        k: int = 10, # the number of top categories to return
    ):
        self.window_days = window_days
        self.max_date = max_date
        self.k = k
        
        self._data_service = DataService()

    @property
    def features_size(self) -> int:
        return self.k

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        # Grenze: nur Events in [max_date - window_days, max_date]
        start = self.max_date - timedelta(days=self.window_days)
        recent = events[events["timestamp"] >= start]

        return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)