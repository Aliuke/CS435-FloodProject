import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array


# Initialize Spark

spark = SparkSession.builder \
    .appName("FloodRandomForest") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

BASE = f"hdfs:///user/{os.environ['USER']}/flood-project"

df = spark.read.parquet(f"{BASE}/training_data")

# df.printSchema()
# print(f"Total records: {df.count()}")


# Chronological dataset splits

train = df.filter(F.col("date") < "2017-12-18")

validation = df.filter(
    (F.col("date") >= "2018-01-01") &
    (F.col("date") < "2020-12-18")
)

test = df.filter(F.col("date") >= "2021-01-01")


# Original input features

feature_cols = [
    col for col in df.columns
    if col not in ["county_fips", "date", "flood_today", "label"]
]


# Seasonal feature engineering

def add_seasonality(dataset):
    angle = F.dayofyear("date") * (2 * 3.14159265 / 365.25)

    return dataset.withColumn(
        "season_sin", F.sin(angle)
    ).withColumn(
        "season_cos", F.cos(angle)
    )


train_seasonal = add_seasonality(train)
validation_seasonal = add_seasonality(validation)

# train_seasonal.select(
#     "date", "season_sin", "season_cos"
# ).show(5)


# Precipitation feature engineering

weather = spark.read.csv(
    f"{BASE}/data/prism_weather.csv",
    header=True,
    inferSchema=True
)

weather = weather.withColumn(
    "county_fips",
    F.col("county_fips").cast(df.schema["county_fips"].dataType)
).withColumn(
    "date", F.to_date("date")
)

rain_features = []

for days in [7, 14, 30]:

    window = Window.partitionBy("county_fips") \
        .orderBy("date") \
        .rowsBetween(-(days - 1), 0)

    weather = weather.withColumn(
        f"precip_max_{days}d",
        F.max("precipitation_mm").over(window)
    ).withColumn(
        f"rainy_days_{days}d",
        F.sum(
            F.when(F.col("precipitation_mm") >= 1.0, 1)
            .otherwise(0)
        ).over(window)
    ).withColumn(
        f"precip_std_{days}d",
        F.stddev_pop("precipitation_mm").over(window)
    )

    rain_features.extend([
        f"precip_max_{days}d",
        f"rainy_days_{days}d",
        f"precip_std_{days}d"
    ])

weather = weather.select(
    "county_fips", "date", *rain_features
)


# Combine all 27 features

all_features = (
    feature_cols +
    ["season_sin", "season_cos"] +
    rain_features
)

rain_assembler = VectorAssembler(
    inputCols=all_features,
    outputCol="features"
)


def add_rain_features(dataset):
    return dataset.join(
        weather,
        ["county_fips", "date"],
        "left"
    )


train_enhanced = add_rain_features(train_seasonal)
validation_enhanced = add_rain_features(validation_seasonal)


# Validate enhanced datasets

print(f"Number of features: {len(all_features)}")

for name, dataset, expected in [
    ("Training", train_enhanced, 58788),
    ("Validation", validation_enhanced, 9738)
]:

    count = dataset.count()

    missing = dataset.filter(
        " OR ".join(f"{col} IS NULL" for col in rain_features)
    ).count()

    print(f"{name} records: {count}")
    print(f"{name} missing rainfall features: {missing}")

    assert count == expected, f"{name} row count mismatch"
    assert missing == 0, f"{name} contains missing features"


# Assemble feature vectors

train_enhanced = rain_assembler.transform(train_enhanced)
validation_enhanced = rain_assembler.transform(validation_enhanced)

# train_enhanced.select(*rain_features).show(5)


# Apply optimized class weight

enhanced_train = train_enhanced.withColumn(
    "class_weight",
    F.when(F.col("label") == 1, 12.5).otherwise(1.0)
)

# Final feature selection

final_features = feature_cols + [
    "season_sin",
    "season_cos",
    "precip_std_7d",
    "precip_std_14d",
    "precip_std_30d"
]

final_assembler = VectorAssembler(
    inputCols=final_features,
    outputCol="features"
)

final_train = final_assembler.transform(
    enhanced_train.drop("features")
)

final_validation = final_assembler.transform(
    validation_enhanced.drop("features")
)


# Train optimized model

rf_final = RandomForestClassifier(
    numTrees=75,
    maxDepth=8,
    minInstancesPerNode=10,
    featureSubsetStrategy="all",
    maxBins=32,
    subsamplingRate=0.6,
    weightCol="class_weight",
    seed=42
)

final_model = rf_final.fit(final_train)

final_predictions = final_model.transform(final_validation)

evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    metricName="areaUnderPR"
)

print(f"Final PR-AUC: {evaluator.evaluate(final_predictions):.4f}")


# Classification threshold optimization

scores = final_predictions.withColumn(
    "flood_score", vector_to_array("probability")[1]
).cache()

best_f1 = -1
best_threshold = None

for i in range(5, 96):
    threshold = i / 100

    tp, fp, fn = scores.agg(
        F.sum(F.when((F.col("flood_score") >= threshold) & (F.col("label") == 1), 1).otherwise(0)),
        F.sum(F.when((F.col("flood_score") >= threshold) & (F.col("label") == 0), 1).otherwise(0)),
        F.sum(F.when((F.col("flood_score") < threshold) & (F.col("label") == 1), 1).otherwise(0))
    ).first()

    f1 = 2 * tp / (2 * tp + fp + fn)

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print(f"Best threshold: {best_threshold:.2f}")
print(f"Best F1: {best_f1:.4f}")

scores.unpersist()

final_test = final_assembler.transform(
    add_rain_features(add_seasonality(test))
)

test_predictions = final_model.transform(
    final_test
).withColumn(
    "flood_score", vector_to_array("probability")[1]
).withColumn(
    "prediction",
    (F.col("flood_score") >= best_threshold).cast("double")
)

test_predictions.groupBy(
    "label", "prediction"
).count().show()

for metric in ["areaUnderROC", "areaUnderPR"]:

    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        metricName=metric
    )

    print(f"Test {metric}: {evaluator.evaluate(test_predictions):.4f}")

final_model.write().overwrite().save(
    f"{BASE}/models/random_forest"
)

final_assembler.write().overwrite().save(
    f"{BASE}/models/feature_assembler"
)

test_predictions.select(
    "county_fips",
    "date",
    "label",
    "prediction",
    "flood_score"
).coalesce(1).write.mode("overwrite").option(
    "header", True
).csv(f"{BASE}/rf_predictions")