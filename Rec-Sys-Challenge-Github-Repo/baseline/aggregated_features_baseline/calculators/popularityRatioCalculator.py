import numpy as np
import pandas as pd
from baseline.aggregated_features_baseline.calculators import Calculator
from baseline.aggregated_features_baseline.constants import EMBEDDINGS_DTYPE


class PopularityRatioCalculator(Calculator):
    """
    Calculator that returns the proportion of a user's purchases
    falling into a predefined set of globally top-ranked items.
    """

    def __init__(self, top_values: pd.Index, column: str):
        self.top_set = set(top_values)
        self.column = column

    @property
    def features_size(self) -> int:
        # single ratio feature
        return 1

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        """
        Returns [ratio] where:
          ratio = (# events with column in top_set) / total events
          or 0 if no events.
        """
        total = len(events)
        if total == 0:
            return np.array([0.0], dtype=EMBEDDINGS_DTYPE)
        in_top = events[self.column].isin(self.top_set).sum()
        ratio = in_top / total
        return np.array([ratio], dtype=EMBEDDINGS_DTYPE)
