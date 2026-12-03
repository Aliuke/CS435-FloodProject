"""Write placeholder predictions until the real model exists.

    python viz/make_placeholder.py

The app only reads viz/data/predictions.parquet, with one row per county per day:

    county_fips  int     five-digit FIPS, e.g. 48201
    date         date
    flood_prob   float   predicted chance of a reported flood in the next 14 days (0-1)
    model        str     optional; shown in the app as the prediction source

When the model is ready, have it write the same file and the app needs no changes.

The placeholder is a lookup table, not a model: for each county it splits days into
ten bins by 7-day rainfall and uses the share of days in that bin whose `label` was 1.
It is fitted on every row, test period included, so its accuracy means nothing.
"""
import pandas as pd

from common import DATA, PREDICTIONS, TRAINING_DATA


def main():
    df = pd.read_parquet(TRAINING_DATA, columns=["county_fips", "date", "precip_7d", "label"])
    df["bin"] = df.groupby("county_fips")["precip_7d"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    df["flood_prob"] = df.groupby(["county_fips", "bin"])["label"].transform("mean")
    out = df[["county_fips", "date", "flood_prob"]].copy()
    out["county_fips"] = out["county_fips"].astype(int)
    out["date"] = pd.to_datetime(out["date"]).dt.date
    out["model"] = "Placeholder: 7-day rainfall decile lookup"
    DATA.mkdir(exist_ok=True)
    out.to_parquet(PREDICTIONS, index=False)
    print(f"wrote {PREDICTIONS} ({len(out):,} rows, flood_prob "
          f"{out.flood_prob.min():.3f}-{out.flood_prob.max():.3f})")


if __name__ == "__main__":
    main()
