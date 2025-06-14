import numpy as np
import pandas as pd

from baseline.aggregated_features_baseline.calculators import Calculator
from baseline.aggregated_features_baseline.constants import EMBEDDINGS_DTYPE


class UserChurnTrendCalculator(Calculator):
    """
    Calculator for churn‐related trend features based on a user's purchase history.
    Produces a 3‐dimensional feature vector:
      0. days_since_last_purchase          – Days since the user's most recent purchase
      1. relative_purchase_frequency_drop  – Ratio of purchases in last 14 days to last 30 days
      2. purchase_trend_slope              – Slope of daily purchase counts over the last 30 days
    """

    def __init__(self, max_date: pd.Timestamp):
        """
        Args:
            max_date (pd.Timestamp): Reference timestamp (typically the most recent event date in the dataset).
        """
        # store the “current” time for all churn calculations
        self.now = max_date

    @property
    def features_size(self) -> int:
        """
        Returns
        -------
        int
            Dimensionality of the output vector = 3.
        """
        return 3

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        """
        Compute the three churn features for one user's purchase events.

        Parameters
        ----------
        events : pd.DataFrame
            DataFrame containing this user's purchase events (already filtered
            to 'product_buy'), with at least a 'timestamp' column.

        Returns
        -------
        np.ndarray
            A float32 array of shape (3,) in the order:
            [days_since_last_purchase,
             relative_purchase_frequency_drop,
             purchase_trend_slope]
        """
        days = self._compute_days_since_last_purchase(events)
        rel_drop = self._compute_relative_purchase_frequency_drop(events)
        slope = self._compute_purchase_trend_slope(events)
        return np.array([days, rel_drop, slope], dtype=EMBEDDINGS_DTYPE)

    def _compute_days_since_last_purchase(self, events: pd.DataFrame) -> float:
        """
        Feature 0: days_since_last_purchase
        -----------------------------------
        Compute days between `self.now` and the most recent event timestamp.
        If no events, returns a large default (999.0).
        """
        purchases = events
        last_date = purchases.timestamp.max()
        if pd.isna(last_date):
            return 999.0
        return float((self.now - last_date).days)

    def _compute_relative_purchase_frequency_drop(self, events: pd.DataFrame) -> float:
        """
        Feature 1: relative_purchase_frequency_drop
        -------------------------------------------
        Ratio = (# purchases in last 14 days) / max(# purchases in last 30 days, 1)
        Ensures we never divide by zero.
        """
        purchases = events
        cutoff_14 = self.now - pd.Timedelta(days=14)
        cutoff_30 = self.now - pd.Timedelta(days=30)
        count_14 = purchases[purchases.timestamp >= cutoff_14].shape[0]
        count_30 = purchases[purchases.timestamp >= cutoff_30].shape[0]
        return float(count_14 / max(count_30, 1))

    def _compute_purchase_trend_slope(self, events: pd.DataFrame) -> float:
        """
        Feature 2: purchase_trend_slope
        -------------------------------
        Build a daily time series of purchase counts for the last 30 days,
        then fit a linear regression line to extract its slope.
        Positive slope => increasing activity; negative => declining activity.
        """
        purchases = events
        date_index = pd.date_range(self.now - pd.Timedelta(days=29), self.now)
        daily_counts = (
            purchases.set_index("timestamp")
                     .resample("D")
                     .size()
                     .reindex(date_index, fill_value=0)
        )
        x = np.arange(len(daily_counts))
        # np.polyfit returns [slope, intercept]; take the slope
        slope = np.polyfit(x, daily_counts.values, 1)[0]
        return float(slope)

