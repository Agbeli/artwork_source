"""Train the pipeline and save it to ``trained_models/``."""
import logging

from artwork_regression_model.config import config
from artwork_regression_model.pipeline import model_pipeline
from artwork_regression_model.processing.data_management import load_data, save_pipeline
from artwork_regression_model.processing.preprocessors import cap_target


def run_training() -> None:
    """Fit the pipeline on the training set, replacing the saved model."""
    trainset = load_data(file_name=config.DATA_FILE)
    target = cap_target(trainset[config.TARGET])
    model_pipeline.fit(X=trainset[config.FEATURES], y=target)
    save_pipeline(pipeline_to_persist=model_pipeline)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_training()
