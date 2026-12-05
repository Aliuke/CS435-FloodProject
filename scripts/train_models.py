"""Train and compare flood-risk models: Logistic Regression and XGBoost (PySpark).

    python scripts/train_models.py [--class-weights] [--bootstrap-iters 1000] [--seed 42]

Both models use the same features from data/processed/training_data and predict `label`
(a reported flood within the next 14 days). For each model:

  1. Tune hyperparameters: fit on train_df, pick the setting with the best PR-AUC on val_df.
  2. Tune the decision threshold on val_df (max F1 for the flood class).
  3. Evaluate once on test_df: PR-AUC, ROC-AUC, Brier score, Brier Skill Score (vs. the
     training-set base rate), log loss, and precision/recall/F1 for the flood class.
     PR-AUC and Brier get 95% block-bootstrap CIs, resampling calendar months of test_df.

Class imbalance is handled by threshold tuning; class weights are off unless --class-weights.
The Random Forest baseline lives in a separate script (teammate).

Outputs:
    results/model_comparison.csv   one row per model
    results/calibration.png        reliability diagram, both models
    viz/data/predictions.parquet   test-set predictions: county_fips, date, flood_prob, model
"""
import argparse
import logging
import sys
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

ROOT = Path(__file__).resolve().parent.parent
TRAINING_DATA = ROOT / "data" / "processed" / "training_data"
RESULTS = ROOT / "results"
PREDICTIONS = ROOT / "viz" / "data" / "predictions.parquet"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--class-weights", action="store_true",
                    help="weight the flood class by the train-set imbalance (default: off)")
parser.add_argument("--bootstrap-iters", type=int, default=1000)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

spark = SparkSession.builder.appName("FloodModelTraining").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(str(TRAINING_DATA))

# ===== TRAIN/VAL/TEST SPLITS (teammate, merged in PR #2) =====
# Chronological with 14-day gaps at the boundaries: train 2000-2017, validation 2018-2020,
# test 2021-2024.
SPLITS = ROOT / "data" / "processed" / "splits"
missing = [s for s in ("train", "validation", "test") if not (SPLITS / s).is_dir()]
if missing:
    spark.stop()
    sys.exit(f"ERROR: train/val/test splits are missing: {', '.join(missing)} not found in "
             f"{SPLITS}. Pull main to get the teammate's splits.")

train_df = spark.read.parquet(str(SPLITS / "train"))
val_df   = spark.read.parquet(str(SPLITS / "validation"))
test_df  = spark.read.parquet(str(SPLITS / "test"))
# ==============================================================

# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
LABEL = "label"
ID_COLS = ["county_fips", "date"]
# Team-wide feature set (same 16 as the Random Forest): flood_today is excluded.
EXCLUDED = ["flood_today"]
FEATURES = [c for c in df.columns if c not in ID_COLS + [LABEL] + EXCLUDED]
assert len(FEATURES) == 16, f"expected 16 features, got {len(FEATURES)}: {FEATURES}"
PRECIP_COLS = ["precipitation_mm", "precip_3d", "precip_7d", "precip_14d", "precip_30d"]
assert set(PRECIP_COLS) <= set(FEATURES), "precipitation columns missing from training data"


def prepare(split):
    return split.withColumn(LABEL, F.col(LABEL).cast("double")).cache()


train_df, val_df, test_df = prepare(train_df), prepare(val_df), prepare(test_df)

n_train = train_df.count()
n_pos = train_df.filter(F.col(LABEL) == 1).count()
BASE_RATE = n_pos / n_train
print(f"train {n_train:,} rows (base rate {BASE_RATE:.4f}), val {val_df.count():,}, "
      f"test {test_df.count():,}; {len(FEATURES)} features")

POS_WEIGHT = (n_train - n_pos) / n_pos  # used only with --class-weights
WEIGHT_COL = "class_weight"
if args.class_weights:
    train_df = train_df.withColumn(
        WEIGHT_COL, F.when(F.col(LABEL) == 1, F.lit(POS_WEIGHT)).otherwise(F.lit(1.0))).cache()

# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
# Logistic Regression: log1p on precipitation, standardize, elastic net.
LR_FEATURES = [c for c in FEATURES if c not in PRECIP_COLS] + [f"log1p_{c}" for c in PRECIP_COLS]
log_exprs = ", ".join(f"log1p({c}) AS log1p_{c}" for c in PRECIP_COLS)
lr = LogisticRegression(featuresCol="scaled", labelCol=LABEL, maxIter=200)
if args.class_weights:
    lr.setWeightCol(WEIGHT_COL)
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
    xgb_kwargs = dict(features_col="features", label_col=LABEL, num_workers=1,
                      random_state=args.seed,
                      verbose=False, verbosity=0)  # no per-round log lines
    logging.getLogger("XGBoost-PySpark").setLevel(logging.WARNING)
    if args.class_weights:
        xgb_kwargs["scale_pos_weight"] = POS_WEIGHT
    xgb = SparkXGBClassifier(**xgb_kwargs)
    # Shallow, short ensembles: on validation, deeper/longer ones (depth 5-7, 400 trees) overfit.
    xgb_grid = (ParamGridBuilder()
                .addGrid(xgb.max_depth, [1, 2, 3])
                .addGrid(xgb.learning_rate, [0.05, 0.1])
                .addGrid(xgb.n_estimators, [50, 100, 200])
                .build())
except Exception as e:  # noqa: BLE001
    print(f"xgboost unavailable ({type(e).__name__}: {str(e).strip().splitlines()[0]}); "
          "falling back to Spark GBTClassifier")
    xgb_name = "GBT (xgboost unavailable)"
    xgb = GBTClassifier(featuresCol="features", labelCol=LABEL, seed=args.seed)
    if args.class_weights:
        xgb.setWeightCol(WEIGHT_COL)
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
# numBins=0: exact curves (no down-sampling), so pr_auc_np below reproduces Spark's value.
pr_auc_eval = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="flood_prob",
                                            metricName="areaUnderPR", numBins=0)
roc_auc_eval = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="flood_prob",
                                             metricName="areaUnderROC", numBins=0)


def score(model, split):
    """Model predictions with flood_prob = P(label = 1) as a plain double column."""
    return (model.transform(split)
            .withColumn("flood_prob", vector_to_array("probability")[1])
            .select(*ID_COLS, LABEL, "flood_prob")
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
    """Threshold on p that maximizes flood-class F1 (y, p are numpy arrays)."""
    order = np.argsort(-p, kind="mergesort")
    y, p = y[order], p[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    last = np.r_[np.diff(p) != 0, True]  # last index of each tied score: predict 1 for p >= p_i
    tp, fp, thr = tp[last], fp[last], p[last]
    f1 = 2 * tp / (tp + fp + y.sum())
    return float(thr[np.argmax(f1)])


def pr_auc_np(y, p):
    """Area under the PR curve, computed the way Spark's areaUnderPR does it
    (trapezoid over distinct thresholds, starting at recall 0 with the first precision)."""
    n_pos = y.sum()
    if n_pos == 0:
        return np.nan
    order = np.argsort(-p, kind="mergesort")
    y, p = y[order], p[order]
    last = np.r_[np.diff(p) != 0, True]
    tp = np.cumsum(y)[last]
    fp = np.cumsum(1 - y)[last]
    recall = np.r_[0.0, tp / n_pos]
    precision = tp / (tp + fp)
    precision = np.r_[precision[0], precision]
    return float(np.sum(np.diff(recall) * (precision[1:] + precision[:-1]) / 2))


def block_bootstrap(y, p, blocks, iters, rng):
    """95% CIs for PR-AUC and Brier, resampling whole calendar-month blocks."""
    ids, inverse = np.unique(blocks, return_inverse=True)
    rows_by_block = [np.flatnonzero(inverse == b) for b in range(len(ids))]
    pr, brier = np.empty(iters), np.empty(iters)
    for i in range(iters):
        idx = np.concatenate([rows_by_block[b] for b in rng.integers(0, len(ids), len(ids))])
        pr[i] = pr_auc_np(y[idx], p[idx])
        brier[i] = np.mean((p[idx] - y[idx]) ** 2)
    ci = lambda a: tuple(np.nanpercentile(a, [2.5, 97.5]))  # noqa: E731
    return ci(pr), ci(brier)


def evaluate(preds, threshold, rng):
    eps = 1e-15
    p = F.least(F.greatest(F.col("flood_prob"), F.lit(eps)), F.lit(1 - eps))
    y = F.col(LABEL)
    agg = preds.select(
        F.count("*").alias("n"),
        F.avg(y).alias("pos_rate"),
        F.avg((F.col("flood_prob") - y) ** 2).alias("brier"),
        F.avg((F.lit(BASE_RATE) - y) ** 2).alias("brier_ref"),
        F.avg(-(y * F.log(p) + (1 - y) * F.log(1 - p))).alias("log_loss"),
    ).first()

    labelled = preds.withColumn(
        "prediction", (F.col("flood_prob") >= threshold).cast("double"))
    by_label = {m: MulticlassClassificationEvaluator(
        labelCol=LABEL, predictionCol="prediction", metricName=m, metricLabel=1.0
    ).evaluate(labelled) for m in ("precisionByLabel", "recallByLabel", "fMeasureByLabel")}

    local = preds.select(LABEL, "flood_prob", F.date_format("date", "yyyy-MM").alias("month")) \
                 .toPandas()
    (pr_lo, pr_hi), (br_lo, br_hi) = block_bootstrap(
        local[LABEL].to_numpy(), local["flood_prob"].to_numpy(),
        local["month"].to_numpy(), args.bootstrap_iters, rng)

    return {
        "n_test": agg["n"],
        "test_pos_rate": agg["pos_rate"],
        "train_base_rate": BASE_RATE,
        "pr_auc": pr_auc_eval.evaluate(preds),
        "pr_auc_ci_low": pr_lo,
        "pr_auc_ci_high": pr_hi,
        "roc_auc": roc_auc_eval.evaluate(preds),
        "brier": agg["brier"],
        "brier_ci_low": br_lo,
        "brier_ci_high": br_hi,
        "brier_skill_score": 1 - agg["brier"] / agg["brier_ref"],
        "log_loss": agg["log_loss"],
        "threshold": threshold,
        "precision_flood": by_label["precisionByLabel"],
        "recall_flood": by_label["recallByLabel"],
        "f1_flood": by_label["fMeasureByLabel"],
    }


# --------------------------------------------------------------------------------------
# Train, tune, evaluate
# --------------------------------------------------------------------------------------
rng = np.random.default_rng(args.seed)
rows, test_preds = [], {}
for name, pipeline, grid in MODELS:
    print(f"\n=== {name}: tuning {len(grid)} settings on val ===")
    val_pr, params, model = tune(pipeline, grid)

    val_preds = score(model, val_df).select(LABEL, "flood_prob").toPandas()
    threshold = best_threshold(val_preds[LABEL].to_numpy(), val_preds["flood_prob"].to_numpy())
    print(f"best: {param_str(params)}  val PR-AUC {val_pr:.4f}, threshold {threshold:.4f}")

    preds = score(model, test_df)  # the single evaluation on test
    row = {"model": name, "best_params": param_str(params), "val_pr_auc": val_pr,
           "class_weights": args.class_weights}
    row.update(evaluate(preds, threshold, rng))
    rows.append(row)
    test_preds[name] = preds.select(*ID_COLS, LABEL, "flood_prob").toPandas()
    preds.unpersist()

# --------------------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------------------
RESULTS.mkdir(parents=True, exist_ok=True)
results = pd.DataFrame(rows)
results.to_csv(RESULTS / "model_comparison.csv", index=False)
with pd.option_context("display.max_columns", None, "display.width", 200,
                       "display.float_format", "{:.4f}".format):
    print("\n", results.drop(columns=["best_params"]).set_index("model").T)
print(f"\nwrote {RESULTS / 'model_comparison.csv'}")

# Reliability diagram: 10 quantile bins of predicted probability (equal-width bins would
# leave most bins nearly empty with a 5-6% positive rate).
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, (ax, hx) = plt.subplots(2, 1, figsize=(6.5, 8), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="Perfectly calibrated")
for (name, pdf), color in zip(test_preds.items(), ["#2a6fdb", "#e07b1a"]):
    bins = pd.qcut(pdf["flood_prob"].rank(method="first"), 10, labels=False)
    cal = pdf.groupby(bins).agg(pred=("flood_prob", "mean"), obs=(LABEL, "mean"))
    ax.plot(cal["pred"], cal["obs"], marker="o", color=color, label=name)
    hx.hist(pdf["flood_prob"], bins=50, range=(0, 1), alpha=0.5, color=color, label=name)
top = max(max(p["flood_prob"].max(), p[LABEL].mean()) for p in test_preds.values())
lim = min(1.0, max(0.1, top * 1.05))
ax.set(xlim=(0, lim), ylim=(0, lim), ylabel="Observed flood frequency",
       title="Reliability diagram (test set, 10 quantile bins)")
ax.legend(loc="upper left")
ax.grid(alpha=0.3)
hx.set(xlabel="Predicted flood probability", ylabel="Count", yscale="log")
hx.legend()
fig.tight_layout()
fig.savefig(RESULTS / "calibration.png", dpi=150)
print(f"wrote {RESULTS / 'calibration.png'}")

# Test-set predictions for the visualizer, both models stacked (told apart by `model`).
out = pd.concat([pdf.assign(model=name) for name, pdf in test_preds.items()], ignore_index=True)
out = out[["county_fips", "date", "flood_prob", "model"]]
out["county_fips"] = out["county_fips"].astype(int)
out["date"] = pd.to_datetime(out["date"]).dt.date
out["flood_prob"] = out["flood_prob"].astype(float)
PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
out.to_parquet(PREDICTIONS, index=False)
print(f"wrote {PREDICTIONS} ({len(out):,} rows)")

spark.stop()
