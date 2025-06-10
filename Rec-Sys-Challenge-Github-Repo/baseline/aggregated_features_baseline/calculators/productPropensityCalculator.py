import numpy as np
import pandas as pd

from datetime import timedelta

from baseline.aggregated_features_baseline.data_service import DataService
from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator

class ProductPropensityCalculator(Calculator):
    """
    Für jeden User und für jede SKU aus der vorgegebenen Liste
    einen Count der product_buy-Events in den letzten 14 Tagen zurückliefern.
    """

    def __init__(
        self,
        max_date: pd.Timestamp,
        window_days: int = 14,
    ):
        self._data_service = DataService()

        self.skus = self._data_service.propensity_skus
        self.window_days = window_days
        self.max_date = max_date
        # Mapping SKU -> Position im Feature-Vektor
        self._sku_to_idx = {int(s): i for i, s in enumerate(self.skus)}

    @property
    def features_size(self) -> int:
        return len(self.skus)

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        # Grenze: nur Events in [max_date - window_days, max_date]
        start = self.max_date - timedelta(days=self.window_days)
        recent = events[events["timestamp"] >= start]

        # Zähle Käufe pro SKU
        counts = recent["sku"].value_counts()

        # Ergebnis-Vektor initialisieren
        feats = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
        for sku, cnt in counts.items():
            idx = self._sku_to_idx.get(int(sku))
            if idx is not None:
                feats[idx] = cnt
        return feats

