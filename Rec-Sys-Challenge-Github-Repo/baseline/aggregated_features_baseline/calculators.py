import numpy as np
import pandas as pd
import re

from abc import ABC, abstractmethod, abstractproperty
from datetime import timedelta
from typing import List

from baseline.aggregated_features_baseline.constants import (
    EMBEDDINGS_DTYPE,
)


def raise_err_if_incorrect_form(string_representation_of_vector: str):
    """
    Checks if string_representation_of_vector has the correct form.

    Correct form is a string representing list of ints with arbitrary number of spaces in between.

    Args:
        string_representation_of_vector (str): potential string representation of vector
    """
    m = re.fullmatch(r"\[( *\d* *)*\]", string=string_representation_of_vector)
    if m is None:
        raise ValueError(
            f"{string_representation_of_vector} is incorrect form of string representation of vector – correct form is: '[( *\d* *)*]'"
        )


def parse_to_array(string_representation_of_vector: str) -> np.ndarray:
    """
    Parses string representing vector of integers into array of integers.

    Args:
        string_representation_of_vector (str): string representing vector of ints e.g. '[11 2 3]'
    Returns:
        np.ndarray: array of integers obtained from string representation
    """
    raise_err_if_incorrect_form(
        string_representation_of_vector=string_representation_of_vector
    )
    string_representation_of_vector = string_representation_of_vector.replace(
        "[", ""
    ).replace("]", "")
    return np.array(
        [int(s) for s in string_representation_of_vector.split(" ") if s != ""]
    ).astype(dtype=EMBEDDINGS_DTYPE)


class Calculator(ABC):
    """
    Calculator interface for computing features and storing their size.
    """

    @abstractproperty
    def features_size(self) -> int:
        """
        Calculates features size for calculator.
        """
        pass

    @abstractmethod
    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        """
        This method computes features for a single collection of events.

        Args:
            events (pd.DataFrame): DataFrame containing the events data.
        Returns:
            np.ndarray: feature vector
        """
        pass


class QueryFeaturesCalculator(Calculator):
    """
    Calculator class for computing query features for a search_query event type.
    The feature vector is the average of all query embeddings from search_query events in user's history.
    """

    def __init__(self, query_column: str, single_query: str):
        """
        Args:
            query_column (str): Name of column containing quantized text embeddings.
            single_query (str): A sample string representation of quantized (integer) text embedding vector.
        """
        self.query_column = query_column
        self.query_size = len(parse_to_array(single_query))

    @property
    def features_size(self) -> int:
        return self.query_size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        quantized_query_representations = np.stack(
            [
                parse_to_array(string_representation_of_vector=v)
                for v in events[self.query_column].values
            ],
            axis=0,
        )
        return quantized_query_representations.mean(axis=0)


class StatsFeaturesCalculator(Calculator):
    """
    Calculator class for computing statistical features for a given event type.
    The feature vector includes the count of occurrences of specified column values within given time windows in user's history.
    Multiple time windows and columns combination can be used to create features.
    """

    def __init__(
        self,
        num_days: List[int],
        max_date: pd.Timestamp,
        columns: List[str],
        unique_values: dict[str, pd.Index],
    ):
        """
        Args:
            num_days (List[int]): List of time windows (in days) for generating features.
            max_date (datetime): The latest event date in the training input data.
            columns (List[str]): Columns to be used for feature generation.
            unique_values (Dict[List]): A dictionary with each key being a column name and
            the corresponding value being a list of selected
            number of top values for that column.
        """
        self._num_days = num_days
        self._max_date = max_date
        self._columns = columns
        self._unique_values = unique_values

    @property
    def features_size(self) -> int:
        return (
            sum((len(self._unique_values[column]) for column in self._columns))
            * len(self._num_days)
            + 1
        )

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
        features[0] = events.shape[0]
        pointer = 1
        timestamps = events["timestamp"].sort_values()
        for days in self._num_days:
            start_date = self._max_date - timedelta(days=days)
            idx = timestamps.searchsorted(start_date)
            for column in self._columns:
                features_to_write = features[
                    pointer : pointer + len(self._unique_values[column])
                ]
                values = events[column].to_numpy()[idx:]
                for val in np.unique(values):
                    features_to_write[self._unique_values[column] == val] += np.sum(
                        values == val
                    )
                pointer += len(self._unique_values[column])
        return features


class ProductPropensityCalculator(Calculator):
    """
    Computes, for each relevant client, a 100‐dim vector of “did‐buy‐SKU?” flags
    where the 100 SKUs come from input/propensity_sku.npy.
    """

    def __init__(self, data_dir: str, relevant_clients: np.ndarray):
        """
        - data_dir: path to the challenge folder (so we can load input/propensity_sku.npy).
        - relevant_clients: a (N,) array of all client IDs we care about,
                            in exactly the order we want the output rows to appear.
        """
        # 1) Load the list of 100 SKUs (dtype=int64, shape=(100,))
        path_to_sku_list = os.path.join(data_dir, "input", "propensity_sku.npy")
        self.top_100_skus: np.ndarray = np.load(path_to_sku_list)

        # 2) We'll keep them as a pandas.Index for fast get_loc()
        self.top_100_skus_index: pd.Index = pd.Index(self.top_100_skus)

        # 3) Keep the relevant_clients array so we can "expand" to all N rows
        self.relevant_clients: np.ndarray = relevant_clients

        # 4) Under the hood, we'll use a StatsFeaturesCalculator to do the raw counting.
        #    It only needs “column='sku'” and our list of 100 SKUs (as an Index).
        from baseline.aggregated_features_baseline.calculators import StatsFeaturesCalculator
        self._count_calc = StatsFeaturesCalculator(
            column="sku",
            unique_values=self.top_100_skus_index
        )

        # Final feature size is 100.
        self._size = len(self.top_100_skus)

    @property
    def features_size(self) -> int:
        return self._size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        """
        - events: DataFrame *already filtered* to only product_buy rows for relevant clients.
                  Should have columns ["client_id", "sku", ...].
        Returns:
          a NumPy array of shape (N, 100), dtype=float16, where N = len(relevant_clients).
          Row i corresponds to relevant_clients[i].
        """
        # 1) Use StatsFeaturesCalculator to get a (U × 100) raw count matrix,
        #    where U = number of users in `events`.
        raw_counts = self._count_calc.compute_features(events)  
        # raw_counts[u, j] = how many times "that user" bought the j-th SKU in top_100_skus.

        # 2) Convert counts → binary flags (1 if count>0, else 0)
        sku_flags = (raw_counts > 0).astype(EMBEDDINGS_DTYPE)
        # sku_flags.shape = (U, 100)

        # 3) Figure out “which user is in which row of raw_counts / sku_flags”
        unique_buy_users = events["client_id"].unique().tolist()
        user_index_map = {user_id: idx for idx, user_id in enumerate(unique_buy_users)}
        # Now user_index_map[u] = row index (0..U-1) of that user in sku_flags.

        # 4) Create an all-zero output of shape (N, 100) for all relevant_clients
        N = len(self.relevant_clients)
        M = self._size  # 100
        expanded_block = np.zeros((N, M), dtype=EMBEDDINGS_DTYPE)

        # 5) For each relevant client, if they appear in user_index_map,
        #    copy that row from sku_flags → expanded_block.
        for i, user_id in enumerate(self.relevant_clients):
            if user_id in user_index_map:
                idx_in_flags = user_index_map[user_id]
                expanded_block[i, :] = sku_flags[idx_in_flags, :]
            # else leave row as all zeros

        return expanded_block