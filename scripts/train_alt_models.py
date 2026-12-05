"""Train comparison models for the Random Forest: Logistic Regression and XGBoost (PySpark).

    python scripts/train_models.py [--seed 42] [--spark-logs]

Same methodology as scripts/train_random_forest.py, so the three models compare fairly:
  * the same 21 features: the 16 base columns of data/processed/training_data (no county_fips,
    date, flood_today or label), plus season_sin/season_cos and precip_std_7d/14d/30d built
    from data/processed/prism_weather.csv exactly as the RF builds them;
  * a class weight of 12.5 on flood rows;
  * the chronological splits in data/processed/splits/ (the same date boundaries the RF uses).

Each model picks its own hyperparameters: a grid search, fitting on train and keeping the
setting with the best validation PR-AUC. The decision threshold is then tuned for flood-class F1
on validation, and the model is evaluated once on test.

Because of the class weight, scores run well above the real flood rate. They rank days; they
are not calibrated probabilities.

Outputs:
    results/model_comparison.csv         one row per model, with the metrics the RF reports
                                         (val PR-AUC, threshold, val F1, test ROC-AUC/PR-AUC,
                                         test confusion matrix and flood-class precision/recall/F1)
    results/xgboost_predictions.parquet  XGBoost test predictions in the visualizer's format:
                                         county_fips, date, flood_score, prediction, threshold, model
"""
import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import SQLTransformer, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
SPLITS = PROCESSED / "splits"
WEATHER_CSV = PROCESSED / "prism_weather.csv"
RESULTS = ROOT / "results"
XGB_PREDICTIONS = RESULTS / "xgboost_predictions.parquet"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--spark-logs", action="store_true",
                    help="show the Spark JVM's and workers' stderr (hidden by default)")
args = parser.parse_args()


def start_spark():
    """Start Spark with the JVM's stderr (and so its Python workers') sent to /dev/null.

    XGBoost's native code prints "Task 0 got rank 0" on every fit, regardless of its
    verbosity settings. The JVM inherits stderr when it starts, so pointing fd 2 at
    /dev/null only while the session is created silences the JVM and workers, while this
    script's own output and errors still show. Spark failures still reach Python as
    exceptions. Has no effect under spark-submit, where the JVM already exists.
    """
    builder = SparkSession.builder.appName("FloodModelTraining")
    if args.spark_logs:
        return builder.getOrCreate()
    saved, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 2)
    try:
        return builder.getOrCreate()
    finally:
        os.dup2(saved, 2)
        os.close(null)
        os.close(saved)


spark = start_spark()
spark.sparkContext.setLogLevel("ERROR")

# Chronological with 14-day gaps at the boundaries: train 2000-2017, validation 2018-2020,
# test 2021-2024 (teammate's splits, PR #2).
train_df = spark.read.parquet(str(SPLITS / "train"))
val_df = spark.read.parquet(str(SPLITS / "validation"))
test_df = spark.read.parquet(str(SPLITS / "test"))

# --------------------------------------------------------------------------------------
# Features: same 21 as scripts/train_random_forest.py
# --------------------------------------------------------------------------------------
LABEL = "label"
ID_COLS = ["county_fips", "date"]
BASE_FEATURES = [c for c in train_df.columns if c not in ID_COLS + ["flood_today", LABEL]]
EXTRA_FEATURES = ["season_sin", "season_cos", "precip_std_7d", "precip_std_14d", "precip_std_30d"]
FEATURES = BASE_FEATURES + EXTRA_FEATURES
assert len(FEATURES) == 21, f"expected 21 features, got {len(FEATURES)}: {FEATURES}"

CLASS_WEIGHT = 12.5  # weight on flood rows, as in the RF
WEIGHT_COL = "class_weight"


def add_seasonality(dataset):
    angle = F.dayofyear("date") * (2 * 3.14159265 / 365.25)
    return dataset.withColumn("season_sin", F.sin(angle)).withColumn("season_cos", F.cos(angle))


weather = (spark.read.csv(str(WEATHER_CSV), header=True, inferSchema=True)
           .withColumn("county_fips", F.col("county_fips").cast(train_df.schema["county_fips"].dataType))
           .withColumn("date", F.to_date("date")))
for days in [7, 14, 30]:
    window = Window.partitionBy("county_fips").orderBy("date").rowsBetween(-(days - 1), 0)
    weather = weather.withColumn(f"precip_std_{days}d",
                                 F.stddev_pop("precipitation_mm").over(window))
weather = weather.select("county_fips", "date", "precip_std_7d", "precip_std_14d", "precip_std_30d")


def prepare(split, name, expected_rows):
    out = (add_seasonality(split)
           .join(weather, ID_COLS, "left")
           .withColumn(LABEL, F.col(LABEL).cast("double"))
           .withColumn(WEIGHT_COL, F.when(F.col(LABEL) == 1, F.lit(CLASS_WEIGHT))
                       .otherwise(F.lit(1.0)))
           .cache())
    rows = out.count()
    missing = out.filter(" OR ".join(f"{c} IS NULL" for c in EXTRA_FEATURES)).count()
    assert rows == expected_rows, f"{name}: {rows} rows, expected {expected_rows}"
    assert missing == 0, f"{name}: {missing} rows missing rainfall features"
    return out


train_df = prepare(train_df, "train", 58788)
val_df = prepare(val_df, "validation", 9738)
test_df = prepare(test_df, "test", 13023)
print(f"train {train_df.count():,}, validation {val_df.count():,}, test {test_df.count():,} rows; "
      f"{len(FEATURES)} features; flood class weight {CLASS_WEIGHT}")

# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
# Logistic Regression: log1p on the (non-negative, right-skewed) precipitation columns,
# standardize, elastic net.
LOG_COLS = ["precipitation_mm", "precip_3d", "precip_7d", "precip_14d", "precip_30d",
            "precip_std_7d", "precip_std_14d", "precip_std_30d"]
assert set(LOG_COLS) <= set(FEATURES), "precipitation columns missing"
LR_FEATURES = [c for c in FEATURES if c not in LOG_COLS] + [f"log1p_{c}" for c in LOG_COLS]
log_exprs = ", ".join(f"log1p({c}) AS log1p_{c}" for c in LOG_COLS)
lr = LogisticRegression(featuresCol="scaled", labelCol=LABEL, weightCol=WEIGHT_COL, maxIter=200)
lr_pipeline = Pipeline(stages=[
    SQLTransformer(statement=f"SELECT *, {log_exprs} FROM __THIS__"),
    VectorAssembler(inputCols=LR_FEATURES, outputCol="features"),
    StandardScaler(inputCol="features", outputCol="scaled", withMean=True, withStd=True),
    lr,
])
lr_grid = (ParamGridBuilder()
           .addGrid(lr.regParam, [1e-4, 1e-3, 1e-2, 1e-1])
           .addGrid(lr.elasticNetParam, [0.0, 0.25, 0.5, 0.75, 1.0])
           .build())

# XGBoost, with Spark's GBTClassifier as fallback. xgboost can fail on import with
# ImportError (not installed) or XGBoostError (e.g. missing OpenMP runtime on macOS).
assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
try:
    from xgboost.spark import SparkXGBClassifier

    xgb_name = "XGBoost"
    xgb = SparkXGBClassifier(features_col="features", label_col=LABEL, num_workers=1,
                             scale_pos_weight=CLASS_WEIGHT, random_state=args.seed,
                             verbose=False, verbosity=0)  # no per-round log lines
    logging.getLogger("XGBoost-PySpark").setLevel(logging.WARNING)
    xgb_grid = (ParamGridBuilder()
                .addGrid(xgb.max_depth, [1, 2, 3])
                .addGrid(xgb.learning_rate, [0.05, 0.1])
                .addGrid(xgb.n_estimators, [50, 100, 200])
                .build())
except Exception as e:  # noqa: BLE001
    print(f"xgboost unavailable ({type(e).__name__}: {str(e).strip().splitlines()[0]}); "
          "falling back to Spark GBTClassifier")
    xgb_name = "GBT (xgboost unavailable)"
    xgb = GBTClassifier(featuresCol="features", labelCol=LABEL, weightCol=WEIGHT_COL,
                        seed=args.seed)
    xgb_grid = (ParamGridBuilder()
                .addGrid(xgb.maxDepth, [1, 2, 3])
                .addGrid(xgb.stepSize, [0.05, 0.1])
                .addGrid(xgb.maxIter, [50, 100, 200])
                .build())
xgb_pipeline = Pipeline(stages=[assembler, xgb])

MODELS = [("Logistic Regression", lr_pipeline, lr_grid), (xgb_name, xgb_pipeline, xgb_grid)]

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
pr_auc_eval = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="flood_score",
                                            metricName="areaUnderPR")
roc_auc_eval = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="flood_score",
                                             metricName="areaUnderROC")


def score(model, split):
    """Model predictions with flood_score = class-1 probability as a plain double column."""
    return (model.transform(split)
            .withColumn("flood_score", vector_to_array("probability")[1])
            .select(*ID_COLS, LABEL, "flood_score")
            .cache())


def param_str(param_map):
    return "; ".join(f"{p.name}={v}" for p, v in sorted(param_map.items(), key=lambda x: x[0].name))


def tune(pipeline, grid):
    """Fit each grid point on train_df; return the one with the best val_df PR-AUC."""
    best = None
    for i, params in enumerate(grid, 1):
        model = pipeline.fit(train_df, params)
        preds = score(model, val_df)
        val_pr = pr_auc_eval.evaluate(preds)
        preds.unpersist()
        print(f"  [{i:2d}/{len(grid)}] {param_str(params)}  val PR-AUC {val_pr:.4f}")
        if best is None or val_pr > best[0]:
            best = (val_pr, params, model)
    return best


def best_threshold(y, p):
    """Threshold on p that maximizes flood-class F1, and that F1 (y, p are numpy arrays)."""
    order = np.argsort(-p, kind="mergesort")
    y, p = y[order], p[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    last = np.r_[np.diff(p) != 0, True]  # last index of each tied score: predict 1 for p >= p_i
    tp, fp, thr = tp[last], fp[last], p[last]
    f1 = 2 * tp / (tp + fp + y.sum())
    best = int(np.argmax(f1))
    return float(thr[best]), float(f1[best])


def evaluate(preds, threshold):
    """The RF's test metrics: ROC-AUC, PR-AUC and the confusion matrix at the threshold."""
    labelled = preds.withColumn(
        "prediction", (F.col("flood_score") >= threshold).cast("double")).cache()
    print("test confusion matrix:")
    labelled.groupBy(LABEL, "prediction").count().orderBy(LABEL, "prediction").show()
    counts = {(r[LABEL], r["prediction"]): r["count"]
              for r in labelled.groupBy(LABEL, "prediction").count().collect()}
    by_label = {m: MulticlassClassificationEvaluator(
        labelCol=LABEL, predictionCol="prediction", metricName=m, metricLabel=1.0
    ).evaluate(labelled) for m in ("precisionByLabel", "recallByLabel", "fMeasureByLabel")}
    out = {
        "test_roc_auc": roc_auc_eval.evaluate(preds),
        "test_pr_auc": pr_auc_eval.evaluate(preds),
        "tp": counts.get((1.0, 1.0), 0),
        "fp": counts.get((0.0, 1.0), 0),
        "fn": counts.get((1.0, 0.0), 0),
        "tn": counts.get((0.0, 0.0), 0),
        "precision_flood": by_label["precisionByLabel"],
        "recall_flood": by_label["recallByLabel"],
        "f1_flood": by_label["fMeasureByLabel"],
    }
    return out, labelled


# --------------------------------------------------------------------------------------
# Train, tune, evaluate
# --------------------------------------------------------------------------------------
rows = []
for name, pipeline, grid in MODELS:
    print(f"\n=== {name}: tuning {len(grid)} settings on validation ===")
    val_pr, params, model = tune(pipeline, grid)

    val_preds = score(model, val_df).select(LABEL, "flood_score").toPandas()
    threshold, val_f1 = best_threshold(val_preds[LABEL].to_numpy(),
                                       val_preds["flood_score"].to_numpy())
    print(f"best: {param_str(params)}")
    print(f"validation PR-AUC {val_pr:.4f}, best threshold {threshold:.4f}, best F1 {val_f1:.4f}")

    preds = score(model, test_df)  # the single evaluation on test
    metrics, labelled = evaluate(preds, threshold)
    print(f"test ROC-AUC {metrics['test_roc_auc']:.4f}, test PR-AUC {metrics['test_pr_auc']:.4f}")
    rows.append({"model": name, "best_params": param_str(params), "val_pr_auc": val_pr,
                 "threshold": threshold, "val_f1": val_f1, **metrics})

    if name == xgb_name:  # only XGBoost's predictions are kept
        out = labelled.select(*ID_COLS, "flood_score", "prediction").toPandas()
        out["county_fips"] = out["county_fips"].astype(int)
        out["date"] = pd.to_datetime(out["date"]).dt.date
        out["prediction"] = out["prediction"].astype(int)
        out["threshold"] = threshold
        out["model"] = f"{name}, test period"
        RESULTS.mkdir(parents=True, exist_ok=True)
        out.to_parquet(XGB_PREDICTIONS, index=False)
        print(f"wrote {XGB_PREDICTIONS} ({len(out):,} rows)")
    labelled.unpersist()
    preds.unpersist()

# --------------------------------------------------------------------------------------
# Comparison table
# --------------------------------------------------------------------------------------
RESULTS.mkdir(parents=True, exist_ok=True)
results = pd.DataFrame(rows)
results.to_csv(RESULTS / "model_comparison.csv", index=False)
with pd.option_context("display.max_columns", None, "display.width", 200,
                       "display.float_format", "{:.4f}".format):
    print("\n", results.drop(columns=["best_params"]).set_index("model").T)
print(f"\nwrote {RESULTS / 'model_comparison.csv'}")

spark.stop()
