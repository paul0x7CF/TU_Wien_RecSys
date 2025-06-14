import numpy as np
import pandas as pd

from datetime import timedelta

from baseline.aggregated_features_baseline.data_service import DataService
from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator
from baseline.aggregated_features_baseline.util import convertSecondsToTimeUnit

from baseline.aggregated_features_baseline.calculators import Calculator

class AverageTimeBetweenEventsCalculator(Calculator):
    """
    Calculates the average time between events on a given event type.
    The feature vector contains the arithmetic mean of the time between two events in the given unit.
    """
    def __init__(
        self,
        max_date: pd.Timestamp,
        unit: str = 'days',  # 'seconds', 'minutes', 'hours', 'days
        column: str = 'timestamp', # must be temporal
    ):
        self._max_date = max_date
        self.column = column
        self.unit = unit.lower()

    @property
    def features_size(self) -> int:
        return 1

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        timestamps = events[self.column].sort_values()

        if(timestamps.empty):
            return np.array([np.nan], dtype=EMBEDDINGS_DTYPE)
        
        averageTimeInSeconds = 0.0

        if len(timestamps) > 1:
            time_diffs = timestamps.diff().dropna()
            averageTimeInSeconds = time_diffs.mean().total_seconds()

        averageTeamInSelectedUnit = convertSecondsToTimeUnit(averageTimeInSeconds, self.unit)
        return np.array([averageTeamInSelectedUnit], dtype=EMBEDDINGS_DTYPE)
