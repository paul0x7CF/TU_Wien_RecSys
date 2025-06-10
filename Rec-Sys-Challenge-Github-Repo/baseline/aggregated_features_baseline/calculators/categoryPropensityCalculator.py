import numpy as np
import pandas as pd

from datetime import timedelta

from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator

from baseline.aggregated_features_baseline.calculators import Calculator

class CategoryPropensityCalculator(Calculator):
    """
    For each users events get the top X categories they purchased from in the last Y days
    """
    def __init__(
        self,
        categories: np.ndarray,
        max_date: pd.Timestamp,
        window_days: int = 14,
        k: int = 10, # the number of top categories to return
    ):
        
        # PROPENSITY_CATEGORIES_PATH = os.path.join(
        #     BASE_DIR, "data", "target", "popularity_propensity_category.npy"
        # )

        # raw_skus = np.load(PROPENSITY_CATEGORIES_PATH)
        # skus_series = pd.Series(raw_skus)
        # skus_series = pd.to_numeric(skus_series, errors="coerce")
        # skus_series = skus_series.dropna().astype(np.int64)
        # PROPENSITY_CATEGORIES = skus_series.values

        self.categories = categories
        self.window_days = window_days
        self.max_date = max_date
        self.k = k

    @property
    def features_size(self) -> int:
        return self.k

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        # Grenze: nur Events in [max_date - window_days, max_date]
        start = self.max_date - timedelta(days=self.window_days)
        recent = events[events["timestamp"] >= start]

        return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)