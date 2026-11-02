import json
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

SRC_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = SRC_DIR / "model" / "model.pkl"
DEFAULT_FEATURES_PATH = SRC_DIR / "model" / "model_features.json"
DEFAULT_DEMOGRAPHICS_PATH = SRC_DIR / "data" / "zipcode_demographics.csv"
DEFAULT_SALES_PATH = SRC_DIR / "data" / "kc_house_data.csv"

HOUSE_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "sqft_above",
    "sqft_basement",
]


@dataclass(frozen=True)
class ModelResources:
    model: Any
    model_features: list[str]
    demographics: dict[str, dict[str, float]]
    imputer: KNNImputer


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    with open(model_path, "rb") as model_file:
        return pickle.load(model_file)


def load_features(features_path: str | Path = DEFAULT_FEATURES_PATH) -> list[str]:
    with open(features_path, "r", encoding="utf-8") as features_file:
        return json.load(features_file)


def load_demographics(
    demographics_path: str | Path = DEFAULT_DEMOGRAPHICS_PATH,
) -> dict[str, dict[str, float]]:
    df = pd.read_csv(demographics_path, dtype={"zipcode": str})
    return df.set_index("zipcode").to_dict(orient="index")


def get_demographics(
    zipcode: str, demographics_path: str | Path = DEFAULT_DEMOGRAPHICS_PATH
) -> dict[str, float]:
    demographics = load_demographics(demographics_path)
    return demographics.get(str(zipcode), {})


def build_imputer(
    sales_path: str | Path = DEFAULT_SALES_PATH,
    feature_columns: list[str] = HOUSE_FEATURES,
    n_neighbors: int = 5,
) -> KNNImputer:
    sales_df = pd.read_csv(sales_path, usecols=feature_columns)
    imputer = KNNImputer(n_neighbors=n_neighbors, weights="distance")
    imputer.fit(sales_df[feature_columns].to_numpy(dtype=np.float64))
    return imputer


def load_resources(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    features_path: str | Path = DEFAULT_FEATURES_PATH,
    demographics_path: str | Path = DEFAULT_DEMOGRAPHICS_PATH,
    sales_path: str | Path = DEFAULT_SALES_PATH,
) -> ModelResources:
    return ModelResources(
        model=load_model(model_path),
        model_features=load_features(features_path),
        demographics=load_demographics(demographics_path),
        imputer=build_imputer(sales_path),
    )


@lru_cache(maxsize=1)
def get_resources() -> ModelResources:
    return load_resources()


