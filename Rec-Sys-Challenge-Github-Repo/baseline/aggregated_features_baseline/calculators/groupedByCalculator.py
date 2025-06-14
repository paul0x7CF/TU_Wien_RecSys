import numpy as np
import pandas as pd

from datetime import timedelta

from baseline.aggregated_features_baseline.data_service import DataService
from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator
from baseline.aggregated_features_baseline.util import convertSecondsToTimeUnit

class GroupedByCalculator(Calculator):
    """
    Splits the events along the supplied group_by column
    and forwards events only for mathing columns to a generic calculator
    """
    def __init__(
        self,
        calculator: Calculator,
        group_by: str,
        targets: pd.DataFrame,
    ):
        self.calculator = calculator
        self.group_by = group_by

        self.targets = targets
        self._target_to_idx = {int(s): i for i, s in enumerate(self.targets)}

    @property
    def features_size(self) -> int:
        return self.targets.shape[0] * self.calculator.features_size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        if self.group_by not in events.columns:
            raise ValueError(f"Column '{self.group_by}' not found in events DataFrame.")
        
        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        grouped_events = events.groupby(self.group_by)
        for group_value, group_events in grouped_events:
            if group_value not in self._target_to_idx:
                continue
            
            idx = self._target_to_idx[group_value]
            group_features = self.calculator.compute_features(group_events)
            
            start_idx = idx * self.calculator.features_size
            end_idx = start_idx + self.calculator.features_size
            features[start_idx:end_idx] = group_features

        return features