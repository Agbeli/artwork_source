"""Custom scikit-learn transformers used by the pipeline.

The saved model refers to these classes by name and module, so renaming or
moving one makes the existing .pkl file unloadable until you retrain.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold


class TargetEncoder(TransformerMixin, BaseEstimator):
    """Encode categories by their average target and how often they occur.

    Each column is replaced by the mean target of its category, pulled towards
    the overall mean for rare categories, and gains a ``<column>_count`` column
    holding the log of the category's frequency. Unseen categories get the
    overall mean and a count of zero.

    ``fit_transform`` encodes each training row using only the other folds, so
    that a row's own target does not leak into its features.
    """

    def __init__(self, variables, smoothing=2.0, n_splits=5, random_state=None):
        self.variables = variables
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y):
        self.overall_mean_, self.encodings_ = self._learn(X, np.ravel(y))
        return self

    def transform(self, X):
        return self._encode(X, self.overall_mean_, self.encodings_)

    def fit_transform(self, X, y):
        y = np.ravel(y)
        self.fit(X, y)
        folds = KFold(self.n_splits, shuffle=True, random_state=self.random_state)
        encoded, positions = [], []
        for fit_rows, encode_rows in folds.split(X):
            learned = self._learn(X.iloc[fit_rows], y[fit_rows])
            encoded.append(self._encode(X.iloc[encode_rows], *learned))
            positions.append(encode_rows)
        return pd.concat(encoded).iloc[np.argsort(np.concatenate(positions))]

    def _learn(self, X, y):
        overall_mean = y.mean()
        encodings = {}
        for variable in self.variables:
            stats = pd.Series(y).groupby(X[variable].to_numpy()).agg(["sum", "count"])
            mean = (stats["sum"] + self.smoothing * overall_mean) / (stats["count"] + self.smoothing)
            encodings[variable] = (mean, np.log1p(stats["count"]))
        return overall_mean, encodings

    def _encode(self, X, overall_mean, encodings):
        X = X.copy()
        for variable, (mean, log_count) in encodings.items():
            labels = X[variable]
            X[variable] = labels.map(mean).astype(float).fillna(overall_mean)
            X[f"{variable}_count"] = labels.map(log_count).astype(float).fillna(0.0)
        return X


def cap_target(y: pd.DataFrame) -> np.ndarray:
    """Cap the target at its 90th percentile."""
    upper = y.quantile(0.9)
    return np.where(y > upper, upper, y)
