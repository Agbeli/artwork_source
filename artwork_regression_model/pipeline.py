"""Definition of the (unfitted) feature engineering and model pipeline."""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline

from artwork_regression_model.config import config
from artwork_regression_model.processing.preprocessors import TargetEncoder

regressor = Pipeline(
    [
        ("target_encoder", TargetEncoder(config.CATEGORICAL_FEATURES, random_state=110)),
        (
            "extra_trees",
            ExtraTreesRegressor(
                n_estimators=100,
                min_samples_leaf=2,
                max_features=0.5,
                n_jobs=-1,
                random_state=110,
            ),
        ),
    ]
)

# Train on log(price) and convert predictions back to dollars.
model_pipeline = TransformedTargetRegressor(regressor, func=np.log, inverse_func=np.exp)
