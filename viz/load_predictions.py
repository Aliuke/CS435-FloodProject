"""Convert the random forest's test-set predictions into the app's format.

    python viz/load_predictions.py

Reads data/processed/rf_predictions.csv, written by scripts/train_random_forest.py:

    county_fips, date, label, prediction, flood_score

Writes viz/data/predictions.parquet, one row per county per day:

    county_fips  int     five-digit FIPS, e.g. 48201
    date         date
    flood_score  float   the model's score for a reported flood in the next 14 days (0-1)
    prediction   int     the model's call: 1 when flood_score >= threshold
    threshold    float   the cut-off the model used, tuned for F1 on the validation set
    model        str     shown in the app as the prediction source

flood_score is the random forest's class-1 probability, but the model was trained with
class weights, so the score runs far above the real flood rate: it ranks days, it is not
a calibrated chance.
"""
import pandas as pd

from common import DATA, PREDICTIONS, RF_PREDICTIONS_CSV

MODEL_NAME = "Random forest, test period"


def main():
    df = pd.read_csv(RF_PREDICTIONS_CSV, parse_dates=["date"])
    missing = {"county_fips", "date", "prediction", "flood_score"} - set(df.columns)
    if missing:
        raise SystemExit(f"{RF_PREDICTIONS_CSV.name} is missing columns: {sorted(missing)}")
    dupes = df.duplicated(["county_fips", "date"]).sum()
    if dupes:
        raise SystemExit(f"{dupes} duplicate county/date rows in {RF_PREDICTIONS_CSV.name}")

    # The training script picks the threshold from 0.01 steps and does not save it, so
    # recover it from the calls and check that it separates them exactly.
    threshold = round(df.loc[df.prediction == 1, "flood_score"].min(), 2)
    called = df.flood_score >= threshold
    if not (called == (df.prediction == 1)).all():
        raise SystemExit("prediction does not match a single flood_score threshold")

    out = pd.DataFrame({
        "county_fips": df.county_fips.astype(int),
        "date": df.date.dt.date,
        "flood_score": df.flood_score.astype(float),
        "prediction": df.prediction.astype(int),
        "threshold": threshold,
        "model": MODEL_NAME,
    })
    DATA.mkdir(exist_ok=True)
    out.to_parquet(PREDICTIONS, index=False)
    print(f"wrote {PREDICTIONS} ({len(out):,} rows, {out.date.min()} to {out.date.max()}, "
          f"threshold {threshold:.2f}, {out.prediction.sum():,} flood calls)")


if __name__ == "__main__":
    main()
