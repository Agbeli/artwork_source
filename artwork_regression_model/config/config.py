"""Paths, feature lists and file names used across the package."""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
TRAINED_MODEL_DIR = PACKAGE_ROOT / "trained_models"
DATASET_DIR = PACKAGE_ROOT / "datasets"

DATA_FILE = "trainset.csv"
TESTSET = "testset.csv"

PIPELINE_FILE_NAME = "artwork_regression_model"
PIPELINE_SAVE_FILE = f"{PIPELINE_FILE_NAME}.pkl"

TARGET = ["price_usd"]

# Columns the pipeline expects as input, in the order it was trained on.
FEATURES = [
    "artist",
    "country",
    "country_group",
    "artwork",
    "type",
    "auction_house",
    "auction_location",
    "cm_x",
    "cm_y",
    "year_sold",
    "month_sold",
]

CATEGORICAL_FEATURES = [
    "artist",
    "country",
    "country_group",
    "artwork",
    "type",
    "auction_house",
    "auction_location",
]
FLOAT_FEATURES = ["cm_x", "cm_y"]
