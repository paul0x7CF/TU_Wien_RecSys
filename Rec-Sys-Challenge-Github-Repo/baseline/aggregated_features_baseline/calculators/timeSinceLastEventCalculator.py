import numpy as np
import pandas as pd

from datetime import timedelta

from baseline.aggregated_features_baseline.data_service import DataService
from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator
from baseline.aggregated_features_baseline.util import convertSecondsToTimeUnit

from baseline.aggregated_features_baseline.calculators import Calculator

class TimeSinceLastEventCalculator(Calculator):
    """
    Calculates the time since the last event on a given event type.
    The feature vector contains the time in the selected unit between the most recent event and the max_date (overall last recorded event).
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

        lastEvent = timestamps.iloc[-1]
        timeSinceLastEventInSeconds = (self._max_date - lastEvent).total_seconds()
        timeSinceLastEventInSelectedUnit = convertSecondsToTimeUnit(timeSinceLastEventInSeconds, self.unit)

        return np.array([timeSinceLastEventInSelectedUnit], dtype=EMBEDDINGS_DTYPE)