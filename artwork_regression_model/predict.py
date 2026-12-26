"""Price predictions from the saved pipeline."""
import typing as t
from functools import lru_cache

import pandas as pd

from artwork_regression_model.config import config
from artwork_regression_model.processing.data_management import load_data, load_pipeline
from artwork_regression_model.processing.validation import validate_input


@lru_cache(maxsize=1)
def get_model():
    """Load the saved pipeline on first use and reuse it afterwards."""
    return load_pipeline(file_name=config.PIPELINE_SAVE_FILE)


def make_predictions(*, input_data: t.Union[pd.DataFrame, dict]) -> dict:
    """Predict prices in US dollars.

    Args:
        input_data: rows containing every column in ``config.FEATURES``.

    Returns:
        ``{"price": array of shape (n_rows, 1)}``

    Raises:
        ValueError: if columns or required values are missing.
    """
    data = validate_input(pd.DataFrame(input_data))
    return {"price": get_model().predict(data)}


def main() -> None:
    """Predict the first row of the test set as a quick check of the model."""
    sample = load_data(file_name=config.TESTSET).head(1)
    price = make_predictions(input_data=sample)["price"][0][0]
    print(f"actual price:    ${sample[config.TARGET[0]].iloc[0]:.2f}")
    print(f"predicted price: ${price:.2f}")


if __name__ == "__main__":
    main()
