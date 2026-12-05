from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, count, sum, avg, max, min, round
)
import gdown
import os

# 1. Spark Session
spark = SparkSession.builder \
    .appName("FraudX") \
    .master("local[2]") \
    .config("spark.sql.shuffle.partitions", "4") \
    .config("spark.default.parallelism", "2") \
    .config("spark.sql.adaptive.enabled", "true") \
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
    .config("spark.sql.adaptive.skewJoin.enabled", "true") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Data Loading
file_id = "1nv8oDIJpH5BRRjF4VQmJUcQE6N3_xVqZ"
url = f"https://drive.google.com/uc?id={file_id}"
output = "data_transactions.csv"

if not os.path.exists(output):
    downloaded_file = gdown.download(url, output, quiet=False)

    if downloaded_file is None or not os.path.exists(output):
        raise Exception("Dataset download failed. Check Google Drive link permissions.")

if os.path.getsize(output) == 0:
    raise Exception("Dataset file is empty.")

df = spark.read.csv(
    output,
    header=True,
    inferSchema=True
)

print("Dataset Loaded Successfully")

df.show(10)
df.printSchema()

# 3. Data Exploration
print("Total Rows:", df.count())
print("Total Columns:", len(df.columns))

df.describe().show()

print("Columns:", df.columns)

# 4. Missing Values Analysis
missing_values = df.select([
    sum(
        when(col(c).isNull(), 1).otherwise(0)
    ).alias(c)
    for c in df.columns
])

missing_values.show()

# 5. Data Cleaning
df = df.dropDuplicates()

df = df.na.drop(subset=[
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud"
])

df = df.filter(col("amount") >= 0)

df = df.filter(col("isFraud").isin(0, 1))

print("Clean Rows:", df.count())

# 6. Data Selection
df.select(
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "isFraud"
).show()

# 7. Data Filtering
fraud = df.filter(col("isFraud") == 1)

normal = df.filter(col("isFraud") == 0)

print("Fraud Transactions:", fraud.count())

print("Normal Transactions:", normal.count())

# 8. Data Transformation
df = df.withColumn(
    "amount",
    col("amount").cast("double")
)

df = df.withColumn(
    "risk_level",
    when(col("amount") > 200000, "High")
    .otherwise("Normal")
)

df.show(10)

# 9. Data Aggregation
df.groupBy("type").count().show()

df.groupBy("isFraud").count().show()

df.groupBy("type").sum("amount").show()

df.groupBy("type").agg(
    avg("amount"),
    max("amount"),
    min("amount")
).show()

# 10. Fraud Analysis
df.groupBy("type").agg(
    count("*").alias("Total_Transactions"),
    sum("isFraud").alias("Fraud_Count"),
    round(
        avg("isFraud") * 100,
        4
    ).alias("Fraud_Percentage")
).show()

# 11. Sorting
df.orderBy(
    col("amount").desc()
).limit(10).show()

# 12. Spark SQL
df.createOrReplaceTempView("transactions")

spark.sql("""
    SELECT
        type,
        COUNT(*) AS total
    FROM transactions
    GROUP BY type
    ORDER BY total DESC
""").show()

spark.sql("""
    SELECT
        type,
        COUNT(*) AS fraud_count
    FROM transactions
    WHERE isFraud = 1
    GROUP BY type
""").show()

# 13. Feature Engineering
df = df.withColumn(
    "amount_difference",
    col("oldbalanceOrg") - col("newbalanceOrig")
)

df = df.withColumn(
    "origin_balance_error",
    col("oldbalanceOrg")
    - col("amount")
    - col("newbalanceOrig")
)

df = df.withColumn(
    "destination_difference",
    col("newbalanceDest") - col("oldbalanceDest")
)

df.show(10)

# 14. Cache and Partition
print("Partitions:", df.rdd.getNumPartitions())

# 15. Save Clean Data
df.write \
    .mode("overwrite") \
    .parquet("output/clean_transactions")

print("Spark Processing Completed")

# 16. Stop Spark
spark.stop()
