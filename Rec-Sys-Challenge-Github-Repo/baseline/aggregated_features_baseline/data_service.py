import os
import numpy as np
import pandas as pd


BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)
)

class DataService:
    _instance = None

    propensity_skus: np.ndarray = None
    propensity_categories: np.ndarray = None
    product_properties: pd.DataFrame = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DataService, cls).__new__(cls)
            cls._instance._load_data() 
        return cls._instance

    def _load_data(self):
        print("Loading data...")

        self._load_propensity_categories()
        self._load_propensity_skus()
        # self._load_product_properties()

        print("Loading data done!")

    def _load_propensity_categories(self):
        print("Loading propensity_categories ...")
        path = os.path.join(
            BASE_DIR, "data", "target", "propensity_category.npy"
        )
        raw = np.load(path)
        series = pd.Series(raw)
        series = pd.to_numeric(series, errors="coerce")
        series = series.dropna().astype(np.int64)
        self.propensity_categories = series.values

    def _load_propensity_skus(self):
        print("Loading propensity_skus ...")
        path = os.path.join(
            BASE_DIR, "data", "target", "propensity_sku.npy"
        )
        raw = np.load(path)
        # 1) in eine pandas Series packen
        series = pd.Series(raw)
        # 2) zu numerisch konvertieren, Fehler->NaN
        series = pd.to_numeric(series, errors="coerce")
        # 3) alle NaNs und negativen o.ä. rauswerfen und zu int casten
        series = series.dropna().astype(np.int64)
        # 4) zurück ins numpy‐Array
        self.propensity_skus = series.values

    def _load_product_properties(self):
        print("Loading products...")
        # load .parquet file with products
        path = os.path.join(
            BASE_DIR, "data", "product_properties.parquet"
        )
        self.product_properties = pd.read_parquet(path)

        # type conversions
        self.product_properties["sku"] = self.product_properties["sku"].astype(np.int64)
        self.product_properties["category"] = self.product_properties["category"].astype(np.int64)
        self.product_properties["price"] = self.product_properties["price"].astype(np.int64)

def setup_data_service():
    _ = DataService()