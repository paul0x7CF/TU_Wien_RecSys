import numpy as np
import pandas as pd

from datetime import timedelta

from baseline.aggregated_features_baseline.data_service import DataService
from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator
from baseline.aggregated_features_baseline.util import convertSecondsToTimeUnit

class InLastXDaysModifier(Calculator):
    """
    Filters the events to those in the last X days
    and forwards events to the supplied calculator
    """
    def __init__(
        self,
        calculator: Calculator,
        max_date: pd.Timestamp,
        window_days: int = 14,
    ):
        self.calculator = calculator
        self.window_days = window_days
        self.max_date = max_date

    @property
    def features_size(self) -> int:
        return self.calculator.features_size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        start = self.max_date - timedelta(days=self.window_days)
        relevant_events = events[events["timestamp"] >= start]

        features = self.calculator.compute_features(relevant_events)

        return features
    
class InLastXDaysBuilder:
    """
    Builder for InLastXDaysModifier
    """
    def __init__(
        self,
        max_date: pd.Timestamp,
        window_days: int = 14,
    ):
        self.max_date = max_date
        self.window_days = window_days

    def build(self, calculator: Calculator) -> InLastXDaysModifier:
        return InLastXDaysModifier(
            calculator=calculator,
            max_date=self.max_date,
            window_days=self.window_days,
        )