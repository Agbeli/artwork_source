import numpy as np
import pandas as pd
import pytest

from artwork_regression_model.processing.preprocessors import TargetEncoder


def test_unseen_category_gets_overall_mean():
    X = pd.DataFrame({"artist": ["a", "a", "b", "b"]})
    encoder = TargetEncoder(["artist"], smoothing=2.0).fit(X, np.array([1.0, 1.0, 3.0, 3.0]))

    encoded = encoder.transform(pd.DataFrame({"artist": ["a", "new"]}))

    # "a": (1 + 1 + 2 * overall mean of 2) / (2 + 2)
    assert encoded["artist"].tolist() == pytest.approx([1.5, 2.0])
    assert encoded["artist_count"].tolist() == pytest.approx([np.log(3), 0.0])


def test_training_rows_do_not_see_their_own_target():
    X = pd.DataFrame({"artist": list("abcdef"), "row": range(6)})
    y = np.arange(6.0)

    encoded = TargetEncoder(["artist"], n_splits=6, random_state=0).fit_transform(X, y)

    # Every artist is unique, so each row gets the mean of the other rows.
    assert encoded["row"].tolist() == list(range(6))
    assert encoded["artist"].tolist() == pytest.approx([(15 - value) / 5 for value in y])
