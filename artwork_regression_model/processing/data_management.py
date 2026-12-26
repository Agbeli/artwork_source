"""Loading datasets, and saving and loading trained pipelines."""
import logging
import typing as t

import pandas as pd
from joblib import dump, load

from artwork_regression_model.config import config

logger = logging.getLogger(__name__)


def load_data(*, file_name: str) -> pd.DataFrame:
    """Read a CSV file from the datasets directory."""
    return pd.read_csv(config.DATASET_DIR / file_name)


def save_pipeline(*, pipeline_to_persist) -> None:
    """Save the pipeline and delete every other file in the model directory."""
    save_path = config.TRAINED_MODEL_DIR / config.PIPELINE_SAVE_FILE
    remove_old_pipeline(files_to_keep=[config.PIPELINE_SAVE_FILE])
    dump(pipeline_to_persist, save_path, compress=3)
    logger.info("Pipeline saved to %s", save_path)


def load_pipeline(*, file_name: str):
    """Load a saved pipeline from the model directory."""
    trained_model = load(config.TRAINED_MODEL_DIR / file_name)
    logger.info("Pipeline %s loaded", file_name)
    return trained_model


def remove_old_pipeline(*, files_to_keep: t.List[str]) -> None:
    """Delete files in the model directory, except those named and __init__.py."""
    keep = {*files_to_keep, "__init__.py"}
    for model_file in config.TRAINED_MODEL_DIR.iterdir():
        if model_file.is_file() and model_file.name not in keep:
            model_file.unlink()
