"""Web form for predicting the price of an artwork.

Run from the repository root: python -m streamlit run streamlit_app.py
"""
import datetime

import pandas as pd
import streamlit as st

from artwork_regression_model.config import config
from artwork_regression_model.predict import make_predictions
from artwork_regression_model.processing.data_management import load_data

UNSPECIFIED = "unspecified"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


@st.cache_data
def load_choices():
    """Return the known values of each column and each artist's usual origin."""
    data = load_data(file_name=config.DATA_FILE)
    choices = {
        column: sorted(data[column].unique(), key=str.casefold)
        for column in config.CATEGORICAL_FEATURES
        if column != "artwork"
    }
    origins = data.groupby("artist")[["country", "country_group"]].agg(lambda s: s.mode()[0])
    return choices, origins.to_dict("index")


def origin_select(label, column, artist):
    """Select box that starts on the artist's usual value, if there is one."""
    options = choices[column]
    usual = origins.get(artist, {}).get(column)
    return st.selectbox(
        label,
        options,
        index=options.index(usual) if usual else None,
        placeholder="Choose one",
        key=f"{column}-{artist}",  # start afresh when the artist changes
    )


st.set_page_config(page_title="Artwork price prediction", page_icon="🎨")
choices, origins = load_choices()

st.title("Artwork price prediction")
st.write("Estimate what an artwork would sell for at auction.")

st.subheader("Artwork")
artist = st.selectbox(
    "Artist",
    choices["artist"],
    index=None,
    placeholder="Search, or type a new name",
    accept_new_options=True,
)
left, right = st.columns(2)
with left:
    country = origin_select("Country of artist", "country", artist)
with right:
    region = origin_select("Region", "country_group", artist)
with left:
    title = st.text_input("Title", value="Untitled")
with right:
    medium = st.selectbox("Medium", choices["type"], index=choices["type"].index("work on canvas"))
with left:
    width = st.number_input("Width (cm)", min_value=0.5, max_value=2000.0, value=60.0, step=1.0)
with right:
    height = st.number_input("Height (cm)", min_value=0.5, max_value=2000.0, value=60.0, step=1.0)

st.subheader("Sale")
left, right = st.columns(2)
today = datetime.date.today()
with left:
    house = st.selectbox("Auction house", [UNSPECIFIED] + choices["auction_house"])
    year = st.number_input("Year of sale", min_value=1982, max_value=today.year, value=2021)
with right:
    location = st.selectbox("Auction location", [UNSPECIFIED] + choices["auction_location"])
    month = st.selectbox("Month of sale", range(1, 13), index=3, format_func=lambda m: MONTHS[m - 1])
if year > 2021:
    st.caption("The training data ends in 2021, so later years are priced like 2021.")

if st.button("Predict price", type="primary"):
    required = {"artist": artist, "country": country, "region": region, "title": title.strip()}
    missing = [name for name, value in required.items() if not value]
    if missing:
        st.error(f"Please fill in: {', '.join(missing)}.")
    else:
        artwork = pd.DataFrame([{
            "artist": artist,
            "country": country,
            "country_group": region,
            "artwork": title.strip(),
            "type": medium,
            "auction_house": house,
            "auction_location": location,
            "cm_x": width,
            "cm_y": height,
            "year_sold": year,
            "month_sold": month,
        }])
        with st.spinner("Predicting..."):
            price = make_predictions(input_data=artwork)["price"][0][0]
        st.metric("Predicted price", f"${price:,.0f}")
        if artist not in origins:
            st.warning("This artist isn't in the training data, so the estimate is less reliable.")
        st.caption(
            "This is a rough estimate: half of test predictions were off by more than "
            "about \\$2,550. The model can't predict above \\$82,500."
        )
