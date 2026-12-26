import math

import pytest

from artwork_regression_model import api
from artwork_regression_model.config import config
from artwork_regression_model.predict import make_predictions
from artwork_regression_model.processing.data_management import load_data

API_ARGS = [
    "--artist", "Chidi Kwubiri", "--country", "Nigeria",
    "--country_group", "West Africa", "--artwork", "Untitled",
    "--type", "paintings", "--cm_x", "119.5", "--cm_y", "140",
]


@pytest.fixture(scope="module")
def features():
    return load_data(file_name=config.TESTSET)[config.FEATURES]


def test_make_single_prediction(features):
    price = make_predictions(input_data=features[0:1])["price"][0][0]

    assert isinstance(price, float)
    assert math.floor(price) == 3721


def test_make_multi_predictions(features):
    predictions = make_predictions(input_data=features)

    assert len(predictions["price"]) == len(features)


def test_missing_column_is_rejected(features):
    with pytest.raises(ValueError, match="Missing columns: artist"):
        make_predictions(input_data=features[0:1].drop(columns="artist"))


@pytest.mark.parametrize("column", ["artist", "cm_x"])
def test_missing_value_is_rejected(features, column):
    data = features[0:1].copy()
    data[column] = None

    with pytest.raises(ValueError, match=f"Missing values in columns: {column}"):
        make_predictions(input_data=data)


def test_api_prints_price(capsys):
    api.main(API_ARGS + ["--year_sold", "2015"])

    assert capsys.readouterr().out == "price: $2618.13\n"


def test_api_requires_artist():
    with pytest.raises(SystemExit):
        api.main(API_ARGS[2:])
