import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

spark = SparkSession.builder \
    .appName("FloodDataIntegration") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

BASE = f"hdfs:///user/{os.environ['USER']}/flood-project/data"

weather = spark.read.csv(
    f"{BASE}/prism_weather.csv",
    header=True,
    inferSchema=True
)

#weather.printSchema()
#weather.show(5)

floods = spark.read.csv(
    f"{BASE}/noaa_flood_days.csv",
    header=True, inferSchema=True
)

landcover = spark.read.csv(
    f"{BASE}/nlcd_landcover.csv",
    header=True, inferSchema=True
)

elevation = spark.read.csv(
    f"{BASE}/dem_elevation.csv",
    header=True, inferSchema=True
)

for df in [weather, floods, landcover, elevation]:
    df.printSchema()
    #print("Records:", df.count())

df = weather.join(
    floods,
    on=["county_fips", "date"],
    how="left"
).fillna({"flood_today": 0})

#print("Total records:", df.count())
#df.groupBy("flood_today").count().show()

df = df.withColumn("year", F.year("date") - 1)

df = df.join(
    landcover,
    on=["county_fips", "year"],
    how="left"
).drop("year")

df = df.join(
    elevation,
    on="county_fips",
    how="left"
)

#print("Total records:", df.count())
#df.show(5, truncate=False)

df.select([
    F.count(F.when(F.col(c).isNull(), c)).alias(c)
    for c in df.columns
]).show(truncate=False)

window = Window.partitionBy("county_fips").orderBy("date")

for days in [3, 7, 14, 30]:
    df = df.withColumn(
        f"precip_{days}d",
        F.sum("precipitation_mm").over(
            window.rowsBetween(-(days - 1), 0)
        )
    )

#df.show(5)

df = df.withColumn(
    "label",
    F.max("flood_today").over(
        window.rowsBetween(1, 14)
    )
)

#df.groupBy("label").count().show()

df = df.filter(
    (F.col("date") >= F.lit("2000-01-30")) &
    (F.col("date") <= F.lit("2024-12-17"))
)

print("Final records:", df.count())
df.groupBy("label").count().show()

df.write.mode("overwrite").parquet(
    f"hdfs:///user/{os.environ['USER']}/flood-project/training_data"
)

spark.stop()