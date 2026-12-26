"""Command line interface: predict the price of a single artwork."""
import argparse
import typing as t

import pandas as pd

from artwork_regression_model.config import config
from artwork_regression_model.predict import make_predictions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict the sale price of an artwork.")
    parser.add_argument("--artist", required=True, help="Artist name")
    parser.add_argument("--country", required=True, help="Country of artist")
    parser.add_argument("--country_group", required=True, help="Region of country e.g. Middle East")
    parser.add_argument("--artwork", required=True, help="Title of artwork")
    parser.add_argument("--type", required=True, help="Medium e.g. paintings")
    parser.add_argument("--cm_x", required=True, type=float, help="Width in centimeters")
    parser.add_argument("--cm_y", required=True, type=float, help="Height in centimeters")
    parser.add_argument("--auction_house", default="unspecified", help="Auction house (default: %(default)s)")
    parser.add_argument("--auction_location", default="unspecified", help="Auction location (default: %(default)s)")
    parser.add_argument("--year_sold", type=int, default=2021, help="Year of sale (default: %(default)s)")
    parser.add_argument("--month_sold", type=int, default=4, choices=range(1, 13), metavar="1-12",
                        help="Month of sale (default: %(default)s)")
    return parser


def main(argv: t.Optional[t.Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    data = pd.DataFrame([vars(args)], columns=config.FEATURES)
    price = make_predictions(input_data=data)["price"][0][0]
    print(f"price: ${price:.2f}")


if __name__ == "__main__":
    main()
