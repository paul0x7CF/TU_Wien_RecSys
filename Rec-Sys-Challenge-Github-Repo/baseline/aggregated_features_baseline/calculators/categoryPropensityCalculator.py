import numpy as np
import pandas as pd

from datetime import timedelta

from baseline.aggregated_features_baseline.data_service import DataService
from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator

from baseline.aggregated_features_baseline.calculators import Calculator

class CategoryPropensityCalculator(Calculator):
    """
    Calculates how many times the user purchased for any of the propensity_categories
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

        self.categories = self._data_service.propensity_categories
        self._category_to_idx = {int(s): i for i, s in enumerate(self.categories)}

    @property
    def features_size(self) -> int:
        return len(self.categories)

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        startTimestamp = self.max_date - timedelta(days=self.window_days)
        recentEvents = events[events["timestamp"] >= startTimestamp]

        countsPerCategory = recentEvents["category"].value_counts()

        # top k
        # countsPerCategory = countsPerCategory.sort_values(ascending=False)
        # topKCategories = countsPerCategory.head(self.k)
        
        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
        
        for category, cnt in countsPerCategory.items():
            idx = self._category_to_idx.get(int(category))
            if idx is not None:
                features[idx] = cnt

        return features