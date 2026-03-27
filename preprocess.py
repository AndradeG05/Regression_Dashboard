from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "abalone.csv"

COLUMN_NAMES = [
    "Sex",
    "Length",
    "Diameter",
    "Height",
    "Whole weight",
    "Shucked weight",
    "Viscera weight",
    "Shell weight",
    "Rings",
]

TARGET_COLUMN = "Age"
SOURCE_TARGET_COLUMN = "Rings"
CATEGORICAL_COLUMNS = ["Sex"]
NUMERIC_COLUMNS = [
    "Length",
    "Diameter",
    "Height",
    "Whole weight",
    "Shucked weight",
    "Viscera weight",
    "Shell weight",
]
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS


def _build_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def load_dataset(data_path: Path | str = DATA_PATH) -> pd.DataFrame:
    data_file = Path(data_path)
    if not data_file.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_file}'. Place the Abalone CSV in the data folder."
        )

    dataframe = pd.read_csv(data_file, header=None, names=COLUMN_NAMES)
    dataframe["Sex"] = dataframe["Sex"].astype(str).str.strip().str.upper()
    # Age comes from Rings, but Rings is excluded from model inputs to avoid leakage.
    dataframe[TARGET_COLUMN] = dataframe[SOURCE_TARGET_COLUMN] + 1.5
    return dataframe


def prepare_training_data(dataframe: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    features = dataframe[FEATURE_COLUMNS].copy()
    target = dataframe[TARGET_COLUMN].copy()
    return features, target


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("categorical", _build_encoder(), CATEGORICAL_COLUMNS),
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ]
    )


def get_missing_values(dataframe: pd.DataFrame) -> pd.Series:
    return dataframe.isna().sum()


def get_descriptive_stats(dataframe: pd.DataFrame) -> pd.DataFrame:
    stats = dataframe.describe(include="all").transpose()
    numeric_columns = stats.select_dtypes(include="number").columns
    if len(numeric_columns) > 0:
        stats[numeric_columns] = stats[numeric_columns].round(3)
    return stats.fillna("-")


def get_dataset_preview(dataframe: pd.DataFrame, rows: int = 10) -> pd.DataFrame:
    return dataframe.head(rows).copy()


def get_dataset_summary(dataframe: pd.DataFrame) -> Dict[str, float | int | str]:
    return {
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "missing_total": int(dataframe.isna().sum().sum()),
        "age_mean": round(float(dataframe[TARGET_COLUMN].mean()), 2),
        "age_median": round(float(dataframe[TARGET_COLUMN].median()), 2),
        "most_common_sex": str(dataframe["Sex"].mode().iat[0]),
    }
