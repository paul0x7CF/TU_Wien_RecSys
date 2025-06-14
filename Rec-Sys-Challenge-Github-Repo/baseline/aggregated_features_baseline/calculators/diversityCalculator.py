import numpy as np
import pandas as pd
from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator

class DiversityCalculator(Calculator):
    """
    Calculates how the diverse the events are
    ratio between the number of unique values in the suplied colmun
    to the total number of possible options.
    """
    def __init__(
        self,
        target: str,
        values: np.ndarray,
    ):
        self.target = target
        self.values = values

    @property
    def features_size(self) -> int:
        return 1

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        if(self.target not in events.columns):
            raise ValueError(f"Column '{self.target}' not found in events DataFrame.")
        
        relevant_events = events[events[self.target].isin(self.values)]

        unique_values = relevant_events[self.target].nunique()
        total_values = len(self.values)

        diversity_ratio = unique_values / total_values if total_values > 0 else 0
        
        return np.array([diversity_ratio], dtype=EMBEDDINGS_DTYPE)