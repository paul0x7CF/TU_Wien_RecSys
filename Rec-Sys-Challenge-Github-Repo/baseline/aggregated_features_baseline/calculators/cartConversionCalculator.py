import numpy as np
import pandas as pd

from datetime import timedelta

from baseline.aggregated_features_baseline.data_service import DataService
from baseline.aggregated_features_baseline.constants import (EMBEDDINGS_DTYPE)
from baseline.aggregated_features_baseline.calculators import Calculator
from baseline.aggregated_features_baseline.util import convertSecondsToTimeUnit

from baseline.aggregated_features_baseline.calculators import Calculator

class CartConversionCalculator(Calculator):
    """
    Calculates the ratio of purchased SKUs that were previously added to the cart.
    """
    def __init__(
        self,
        cart_data: pd.DataFrame
    ):
        grouped = cart_data.groupby("client_id")["sku"]
        self._cart_skus_by_client = {cid: set(skus) for cid, skus in grouped}

    @property
    def features_size(self) -> int:
        return 1

    def compute_features(self, user_events: pd.DataFrame) -> np.ndarray:
        # Return zero vector if input is empty
        if user_events.empty:
            return np.zeros(1, dtype=EMBEDDINGS_DTYPE)

        # Ensure required columns are present
        required_columns = {"client_id", "sku"}
        if not required_columns.issubset(user_events.columns):
            return np.zeros(1, dtype=EMBEDDINGS_DTYPE)

        # Extract client ID and purchased SKUs
        client = user_events["client_id"].iloc[0]
        purchased = set(user_events["sku"].dropna().unique())

        # Get SKUs the user added to cart
        added_to_cart = self._cart_skus_by_client.get(client, set())

        # If no purchases were made, return zero
        if not purchased:
            return np.zeros(1, dtype=EMBEDDINGS_DTYPE)

        # Compute overlap and ratio
        overlap_count = len(purchased & added_to_cart)
        ratio = overlap_count / len(purchased)

        # Return result as feature vector
        return np.array([ratio], dtype=EMBEDDINGS_DTYPE)
