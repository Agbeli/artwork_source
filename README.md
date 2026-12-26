# Artwork price prediction

Predicts the auction sale price of an artwork, in US dollars, from its artist,
origin, medium, size and sale details. The model is a
scikit-learn Extra Trees regressor. Text columns are encoded by the average price
of each category in the training data. A trained model is included, so you can make predictions without training first.

<img src="docs/demo.gif" width="600" alt="Filling in the web form for a painting by Chidi Kwubiri and getting a predicted price of $2,618">

## Setup

The pinned dependencies are tested with Python 3.9. Run all commands from the
repository root.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Predict a price

### In the browser

```bash
python -m streamlit run streamlit_app.py
```

This opens a form at <http://localhost:8501>. Choosing a known artist fills in
their usual country and region. Press `Ctrl+C` in the terminal to stop it.

### From the command line

```bash
python -m artwork_regression_model.api \
  --artist "Chidi Kwubiri" --country Nigeria --country_group "West Africa" \
  --artwork Untitled --type paintings --cm_x 119.5 --cm_y 140 --year_sold 2015
```

```
price: $2618.13
```

All of these arguments are required except `--year_sold`. The optional arguments
are:

| Argument | Meaning | Default |
| --- | --- | --- |
| `--auction_house` | Auction house | `unspecified` |
| `--auction_location` | Auction location | `unspecified` |
| `--year_sold` | Year of sale | `2021` |
| `--month_sold` | Month of sale, 1-12 | `4` |

### From Python

```python
from artwork_regression_model.config import config
from artwork_regression_model.predict import make_predictions
from artwork_regression_model.processing.data_management import load_data

artworks = load_data(file_name=config.TESTSET)
prices = make_predictions(input_data=artworks)["price"]  # shape (n_rows, 1)
```

The input needs every column listed in `config.FEATURES`; extra columns are
ignored. A `ValueError` is raised if a column is absent, or if a text or size
column has missing values.

For a quick check of the saved model on one test row, run
`python -m artwork_regression_model.predict`.

## Train the model

```bash
python -m artwork_regression_model.trained_pipeline
```

This fits the pipeline on `datasets/trainset.csv` and **replaces** the saved
model in `trained_models/`, deleting any other files there except
`__init__.py`. Training is seeded.

## Run the tests

```bash
python -m pytest
```

Two tests check exact prices from the included model, so update their expected
values if you retrain with different data or settings.

## Project layout

```
streamlit_app.py            Web form
docs/demo.gif               Recording shown above
artwork_regression_model/
├── api.py                  Command line interface
├── predict.py              make_predictions()
├── trained_pipeline.py     Training script
├── pipeline.py             Feature engineering and model definition
├── config/config.py        Paths and feature lists
├── processing/
│   ├── data_management.py  Load data; save and load models
│   ├── preprocessors.py    Custom scikit-learn transformers
│   └── validation.py       Input checks
├── datasets/               Full, training and test data (CSV)
├── trained_models/         Saved model
└── test/                   Tests
```

## Known limitations

- On the test set the median absolute error is about $2,550 and the mean
  absolute error about $20,500. R² is 0.78 on log prices but only 0.15 in
  dollars. Training prices are capped at their 90th percentile ($82,500), so the
  model underestimates expensive works.
- The saved model refers to classes in `preprocessors.py` by name, and is tied to
  the pinned scikit-learn version. Retrain after changing either.
