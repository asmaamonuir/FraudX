from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, sum as spark_sum
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.storagelevel import StorageLevel
import builtins

# =====================================
# 1. Spark Session
# =====================================

spark = SparkSession.builder \
    .appName("FraudX Machine Learning") \
    .master("local[2]") \
    .config("spark.driver.memory", "2g") \
    .config("spark.executor.memory", "2g") \
    .config("spark.sql.shuffle.partitions", "4") \
    .config("spark.default.parallelism", "2") \
    .config("spark.sql.adaptive.enabled", "true") \
    .config("spark.driver.maxResultSize", "512m") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")


# =====================================
# 2. Load Clean Data
# =====================================

print("Loading Dataset...")

df = spark.read.parquet(
    "output/clean_transactions"
)

# Read only required columns
df = df.select(
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "amount_difference",
    "origin_balance_error",
    "destination_difference",
    "isFraud"
)

# Reduce dataset size for local training
df = df.sample(
    withReplacement=False,
    fraction=0.05,
    seed=42
)

# Create label
df = df.withColumn(
    "label",
    col("isFraud").cast("double")
)

# Convert numeric columns
numeric_columns = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "amount_difference",
    "origin_balance_error",
    "destination_difference"
]

for c in numeric_columns:
    df = df.withColumn(c, col(c).cast("double"))

# Remove invalid rows
df = df.dropna(
    subset=numeric_columns + ["type", "label"]
)

print("ML Dataset:", df.count())

df.show(5, truncate=False)


# =====================================
# 3. Train and Test Split
# =====================================

train_data, test_data = df.randomSplit(
    [0.8, 0.2],
    seed=42
)

print("Training Data:", train_data.count())
print("Testing Data:", test_data.count())


# =====================================
# 4. Handle Imbalanced Data
# =====================================

class_counts = {
    row["label"]: row["count"]
    for row in train_data.groupBy("label").count().collect()
}

total_train = builtins.sum(class_counts.values())

fraud_weight = (
    total_train / (2 * class_counts[1.0])
    if class_counts.get(1.0, 0) > 0 else 1
)

normal_weight = (
    total_train / (2 * class_counts[0.0])
    if class_counts.get(0.0, 0) > 0 else 1
)

train_data = train_data.withColumn(
    "class_weight",
    when(col("label") == 1, fraud_weight)
    .otherwise(normal_weight)
)

print("Fraud Weight:", fraud_weight)
print("Normal Weight:", normal_weight)


# =====================================
# 5. Feature Preparation
# =====================================

indexer = StringIndexer(
    inputCol="type",
    outputCol="type_index",
    handleInvalid="keep"
)

encoder = OneHotEncoder(
    inputCols=["type_index"],
    outputCols=["type_vector"]
)

assembler = VectorAssembler(
    inputCols=[
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "amount_difference",
        "origin_balance_error",
        "destination_difference",
        "type_vector"
    ],
    outputCol="features",
    handleInvalid="skip"
)


# =====================================
# 6. Machine Learning Model
# =====================================

lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    weightCol="class_weight",
    maxIter=20,
    regParam=0.01
)

pipeline = Pipeline(
    stages=[
        indexer,
        encoder,
        assembler,
        lr
    ]
)


# =====================================
# 7. Train Model
# =====================================

print("Training Machine Learning Model...")

model = pipeline.fit(train_data)

print("Model Training Completed!")


# =====================================
# 8. Fraud Prediction
# =====================================

predictions = model.transform(test_data)

# Store predictions on disk to reduce RAM usage
predictions = predictions.persist(StorageLevel.DISK_ONLY)

predictions.select(
    "label",
    "prediction",
    "probability"
).show(20, truncate=False)


# =====================================
# 9. Model Evaluation
# =====================================

evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

roc_auc = evaluator.evaluate(predictions)

evaluator.setMetricName("areaUnderPR")

pr_auc = evaluator.evaluate(predictions)

print("ROC AUC:", roc_auc)
print("PR AUC:", pr_auc)


# =====================================
# 10. Confusion Matrix
# =====================================

print("Confusion Matrix:")

predictions.groupBy(
    "label",
    "prediction"
).count().show()


# =====================================
# 11. Performance Metrics
# =====================================

results = predictions.agg(

    spark_sum(
        when(
            (col("label") == 1) &
            (col("prediction") == 1), 1
        ).otherwise(0)
    ).alias("TP"),

    spark_sum(
        when(
            (col("label") == 0) &
            (col("prediction") == 1), 1
        ).otherwise(0)
    ).alias("FP"),

    spark_sum(
        when(
            (col("label") == 1) &
            (col("prediction") == 0), 1
        ).otherwise(0)
    ).alias("FN"),

    spark_sum(
        when(
            (col("label") == 0) &
            (col("prediction") == 0), 1
        ).otherwise(0)
    ).alias("TN")

).first()

tp = results["TP"] or 0
fp = results["FP"] or 0
fn = results["FN"] or 0
tn = results["TN"] or 0

precision = tp / (tp + fp) if tp + fp > 0 else 0

recall = tp / (tp + fn) if tp + fn > 0 else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall > 0 else 0
)

accuracy = (
    (tp + tn) / (tp + tn + fp + fn)
    if tp + tn + fp + fn > 0 else 0
)

print("\n========== FINAL RESULTS ==========")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("===================================")


# =====================================
# 12. Save Model
# =====================================

model.write().overwrite().save(
    "models/fraudx_model"
)

print("Model Saved Successfully!")


# =====================================
# 13. Save Predictions
# =====================================

predictions.select(
    "step",
    "type",
    "amount",
    "label",
    "prediction"
).write.mode("overwrite").csv(
    "output/fraud_predictions",
    header=True
)

print("Predictions Saved Successfully!")


# =====================================
# 14. Finish
# =====================================

predictions.unpersist()

print("\nMachine Learning Completed Successfully!")

spark.stop()