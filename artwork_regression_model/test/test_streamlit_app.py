import pytest
from streamlit.testing.v1 import AppTest

from artwork_regression_model.config import config

APP = str(config.PACKAGE_ROOT.parent / "streamlit_app.py")


def select(app, label):
    return next(box for box in app.selectbox if box.label == label)


@pytest.fixture
def app():
    return AppTest.from_file(APP, default_timeout=30).run()


def test_predicts_same_price_as_command_line(app):
    select(app, "Artist").select("Chidi Kwubiri").run()
    assert select(app, "Country of artist").value == "Nigeria"
    assert select(app, "Region").value == "West Africa"

    select(app, "Medium").select("paintings")
    width, height, year = app.number_input
    width.set_value(119.5)
    height.set_value(140.0)
    year.set_value(2015)
    app.button[0].click().run()

    assert not app.exception
    assert app.metric[0].value == "$2,618"


def test_missing_artist_shows_message(app):
    app.button[0].click().run()

    assert not app.exception
    assert app.error[0].value == "Please fill in: artist, country, region."
