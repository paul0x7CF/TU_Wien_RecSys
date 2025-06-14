import numpy as np
import pandas as pd
from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator

class CountOfEventsCalculator(Calculator):
    """
    Calculates how often a given event occured
    """
    def __init__(
        self,
    ):
        self._ = None

    @property
    def features_size(self) -> int:
        return 1

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        event_count = len(events)
        return np.array([event_count], dtype=EMBEDDINGS_DTYPE)