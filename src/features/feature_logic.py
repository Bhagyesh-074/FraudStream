"""Shared feature transformations for batch training and online scoring."""

from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
ENGINEERED_FEATURES = ["log_amount", "hour_of_day"]
FEATURE_COLUMNS = PCA_FEATURES + ENGINEERED_FEATURES
REQUIRED_RAW_COLUMNS = ["Time", *PCA_FEATURES, "Amount"]


def _transform(values: np.ndarray) -> np.ndarray:
    if not np.isfinite(values).all():
        raise ValueError("Raw features must be finite.")
    time, amount = values[:, 0], values[:, -1]
    if (amount < 0).any() or (time < 0).any():
        raise ValueError("Amount and Time must be nonnegative.")
    return np.column_stack((values[:, 1:-1], np.log1p(amount), (time % 86400) / 3600.0))


def compute_record_features(record: dict[str, Any]) -> np.ndarray:
    """Return one row in canonical order without allocating a pandas frame."""
    missing = [name for name in REQUIRED_RAW_COLUMNS if name not in record]
    if missing:
        raise ValueError(f"Missing required raw columns for feature computation: {missing}")
    values = [record[name] for name in REQUIRED_RAW_COLUMNS]
    if any(pd.api.types.is_scalar(value) and pd.isna(value) for value in values):
        raise ValueError("Found null values in raw columns.")
    if not all(isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) for value in values):
        raise ValueError("Raw features must be numeric.")
    try:
        raw = np.array([values], dtype=float)
    except OverflowError as error:
        raise ValueError("Raw features must be finite.") from error
    return _transform(raw)


def compute_features(data: dict[str, Any] | pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Compute the 30 canonical features and preserve the batch index."""
    if isinstance(data, pd.Series):
        data = data.to_dict()
    if isinstance(data, dict):
        return pd.DataFrame(compute_record_features(data), columns=FEATURE_COLUMNS)
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"Expected dict, Series, or DataFrame, got {type(data)}")

    missing = [name for name in REQUIRED_RAW_COLUMNS if name not in data.columns]
    if missing:
        raise ValueError(f"Missing required raw columns for feature computation: {missing}")
    raw = data[REQUIRED_RAW_COLUMNS]
    if raw.isna().any().any():
        raise ValueError("Found null values in raw columns.")
    if any(not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype) for dtype in raw.dtypes):
        raise ValueError("Raw features must be numeric.")

    return pd.DataFrame(_transform(raw.to_numpy(dtype=float)), index=data.index, columns=FEATURE_COLUMNS)
