"""Checks on the data passed in for prediction."""
import pandas as pd

from artwork_regression_model.config import config


def validate_input(data_input: pd.DataFrame) -> pd.DataFrame:
    """Return the model's feature columns, in training order.

    Raises:
        ValueError: if a feature column is absent, or a categorical or size
            column contains missing values.
    """
    absent = [col for col in config.FEATURES if col not in data_input.columns]
    if absent:
        raise ValueError(f"Missing columns: {', '.join(absent)}")

    required = config.CATEGORICAL_FEATURES + config.FLOAT_FEATURES
    incomplete = [col for col in required if data_input[col].isnull().any()]
    if incomplete:
        raise ValueError(f"Missing values in columns: {', '.join(incomplete)}")

    return data_input[config.FEATURES].copy()
