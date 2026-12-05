import streamlit as st
import pandas as pd
import plotly.express as px
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, sum, avg, desc, when
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

# 1. PAGE SETTINGS
st.set_page_config(
    page_title="FraudX Dashboard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ FraudX - Financial Fraud Detection")
st.write("Financial Transactions Monitoring & Fraud Analysis")

# 2. SPARK SESSION
@st.cache_resource
def create_spark():

    spark = SparkSession.builder \
        .appName("FraudX_Dashboard") \
        .master("local[2]") \
        .config("spark.driver.memory", "3g") \
        .config("spark.sql.shuffle.partitions", "8") \
        .config("spark.default.parallelism", "2") \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()

    return spark

# 3. LOAD DATA
def load_data():

    spark = create_spark()

    df = spark.read.parquet("output/clean_transactions")

    return df

# 4. LOAD DATA
try:

    df = load_data()

    total_transactions = df.count()

    fraud_count = df.filter(
        col("isFraud") == 1
    ).count()

    normal_count = total_transactions - fraud_count

    fraud_percentage = (
        fraud_count / total_transactions * 100
        if total_transactions > 0 else 0
    )

except Exception as e:

    st.error(f"Error loading data: {e}")
    st.stop()

# 5. SIDEBAR FILTERS
st.sidebar.header("Filters")

transaction_types = [
    row["type"]
    for row in df.select("type").distinct().collect()
]

selected_types = st.sidebar.multiselect(
    "Transaction Type",
    transaction_types,
    default=transaction_types
)

filtered_df = df.filter(
    col("type").isin(selected_types))
    

# 6. MAIN METRICS
filtered_total = filtered_df.count()

filtered_fraud = filtered_df.filter(
    col("isFraud") == 1
).count()

filtered_normal = filtered_total - filtered_fraud

filtered_percentage = (
    filtered_fraud / filtered_total * 100
    if filtered_total > 0 else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Transactions",
    f"{filtered_total:,}"
)

col2.metric(
    "Fraud Transactions",
    f"{filtered_fraud:,}"
)

col3.metric(
    "Normal Transactions",
    f"{filtered_normal:,}"
)

col4.metric(
    "Fraud Rate",
    f"{filtered_percentage:.2f}%"
)


st.divider()

# 7. FRAUD VS NORMAL
st.subheader("Fraud vs Normal Transactions")

status_df = pd.DataFrame({
    "Status": ["Fraud", "Normal"],
    "Count": [filtered_fraud, filtered_normal]
})

fig1 = px.pie(
    status_df,
    names="Status",
    values="Count",
    hole=0.4,
    title="Transaction Distribution"
)

st.plotly_chart(fig1, use_container_width=True)

# 8. TRANSACTION TYPES
st.subheader("Transactions by Type")

type_df = (
    filtered_df
    .groupBy("type")
    .agg(count("*").alias("transactions"))
    .orderBy(desc("transactions"))
    .toPandas()
)

fig2 = px.bar(
    type_df,
    x="type",
    y="transactions",
    title="Number of Transactions by Type"
)

st.plotly_chart(fig2, use_container_width=True)

# 9. FRAUD BY TYPE
st.subheader("Fraud by Transaction Type")

fraud_type_df = (
    filtered_df
    .filter(col("isFraud") == 1)
    .groupBy("type")
    .agg(count("*").alias("fraud_count"))
    .orderBy(desc("fraud_count"))
    .toPandas()
)

if not fraud_type_df.empty:

    fig3 = px.bar(
        fraud_type_df,
        x="type",
        y="fraud_count",
        title="Fraud Transactions by Type"
    )

    st.plotly_chart(fig3, use_container_width=True)

else:

    st.info("No fraud transactions found for this filter.")

# 10. TRANSACTION AMOUNTS
st.subheader("Transaction Amount Analysis")

amount_df = (
    filtered_df
    .select("amount")
    .sample(False, 0.05, seed=42)
    .limit(50000)
    .toPandas()
)

if not amount_df.empty:

    fig4 = px.histogram(
        amount_df,
        x="amount",
        nbins=40,
        title="Transaction Amount Distribution"
    )

    st.plotly_chart(fig4, use_container_width=True)

# 11. TOP FRAUD TRANSACTIONS
st.subheader("Top Fraud Transactions")

top_fraud = (
    filtered_df
    .filter(col("isFraud") == 1)
    .select("type", "amount", "oldbalanceOrg", "newbalanceOrig")
    .orderBy(desc("amount"))
    .limit(10)
    .toPandas()
)

st.dataframe(
    top_fraud,
    use_container_width=True
)

# 12. FRAUD SUMMARY
st.subheader("Fraud Summary")

summary_df = (
    filtered_df
    .groupBy("type")
    .agg(
        count("*").alias("total_transactions"),
        sum("isFraud").alias("fraud_count"),
        avg("amount").alias("average_amount")
    )
    .orderBy(desc("fraud_count"))
    .toPandas()
)

st.dataframe(
    summary_df,
    use_container_width=True
)

# 13. FOOTER
st.divider()

st.caption(
    "FraudX | Powered by Apache Spark, Python & Streamlit"
)

# ==========================================
# 14. MACHINE LEARNING
# ==========================================

st.divider()
st.title("🤖 Machine Learning - Fraud Detection")

st.write("Train a Machine Learning model to detect fraudulent transactions.")

if st.button("🚀 Train ML Model", type="primary"):

    with st.spinner("Training model... Please wait"):

        try:
            # Load and prepare sample
            ml_df = df.select(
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
            ).sample(False, 0.05, seed=42)

            ml_df = ml_df.withColumn(
                "label", col("isFraud").cast("double")
            )

            train_data, test_data = ml_df.randomSplit(
                [0.8, 0.2], seed=42
            )

            # Class weights
            counts = {
                row["label"]: row["count"]
                for row in train_data.groupBy("label").count().collect()
            }

            if 0.0 not in counts or 1.0 not in counts:
                raise ValueError("Training sample must contain both classes.")

            total = counts[0.0] + counts[1.0]

            train_data = train_data.withColumn(
                "class_weight",
                when(
                    col("label") == 1.0,
                    total / (2.0 * counts[1.0])
                ).otherwise(
                    total / (2.0 * counts[0.0])
                )
            )

            # Feature preparation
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
                    "step", "amount",
                    "oldbalanceOrg", "newbalanceOrig",
                    "oldbalanceDest", "newbalanceDest",
                    "amount_difference",
                    "origin_balance_error",
                    "destination_difference",
                    "type_vector"
                ],
                outputCol="features",
                handleInvalid="skip"
            )

            lr = LogisticRegression(
                featuresCol="features",
                labelCol="label",
                weightCol="class_weight",
                maxIter=20,
                regParam=0.01
            )

            pipeline = Pipeline(stages=[
                indexer, encoder, assembler, lr
            ])

            # Train
            model = pipeline.fit(train_data)

            # Predict
            predictions = model.transform(test_data)

            # Evaluation
            evaluator = BinaryClassificationEvaluator(
                labelCol="label",
                rawPredictionCol="rawPrediction",
                metricName="areaUnderROC"
            )

            roc_auc = evaluator.evaluate(predictions)

            evaluator.setMetricName("areaUnderPR")
            pr_auc = evaluator.evaluate(predictions)

            # Confusion Matrix values
            results = predictions.agg(
                sum(when(
                    (col("label") == 1) &
                    (col("prediction") == 1), 1
                ).otherwise(0)).alias("TP"),

                sum(when(
                    (col("label") == 0) &
                    (col("prediction") == 1), 1
                ).otherwise(0)).alias("FP"),

                sum(when(
                    (col("label") == 1) &
                    (col("prediction") == 0), 1
                ).otherwise(0)).alias("FN"),

                sum(when(
                    (col("label") == 0) &
                    (col("prediction") == 0), 1
                ).otherwise(0)).alias("TN")
            ).first()

            tp = results["TP"] or 0
            fp = results["FP"] or 0
            fn = results["FN"] or 0
            tn = results["TN"] or 0

            accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall > 0 else 0
            )

            # Save model
            model.write().overwrite().save(
                "models/fraudx_model"
            )

            # Save predictions
            predictions.select(
                "step", "type", "amount",
                "label", "prediction",
                vector_to_array("probability")[1].alias("fraud_probability")
            ).write.mode("overwrite").option(
                "header", True
            ).csv("output/fraud_predictions")

            st.session_state["ml_metrics"] = {
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
                "ROC-AUC": roc_auc,
                "PR-AUC": pr_auc
            }

            st.session_state["ml_confusion"] = {
                "TP": tp, "FP": fp, "FN": fn, "TN": tn
            }

            st.session_state["ml_done"] = True

            st.success("Model trained and saved successfully!")

        except Exception as e:
            st.error(f"ML Error: {e}")


# ==========================================
# 15. MODEL RESULTS
# ==========================================

if st.session_state.get("ml_done", False):

    st.subheader("📊 Model Performance")

    metrics = st.session_state["ml_metrics"]

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
    c2.metric("Precision", f"{metrics['Precision']:.2%}")
    c3.metric("Recall", f"{metrics['Recall']:.2%}")

    c4, c5, c6 = st.columns(3)

    c4.metric("F1 Score", f"{metrics['F1 Score']:.2%}")
    c5.metric("ROC-AUC", f"{metrics['ROC-AUC']:.4f}")
    c6.metric("PR-AUC", f"{metrics['PR-AUC']:.4f}")

    st.subheader("Confusion Matrix")

    cm = st.session_state["ml_confusion"]

    cm_df = pd.DataFrame(
        [
            [cm["TN"], cm["FP"]],
            [cm["FN"], cm["TP"]]
        ],
        index=["Actual Normal", "Actual Fraud"],
        columns=["Predicted Normal", "Predicted Fraud"]
    )

    st.dataframe(cm_df, use_container_width=True)

    st.subheader("Model Evaluation")

    metrics_df = pd.DataFrame({
        "Metric": list(metrics.keys()),
        "Score": list(metrics.values())
    })

    fig = px.bar(
        metrics_df,
        x="Metric",
        y="Score",
        title="Machine Learning Performance",
        range_y=[0, 1]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success("FraudX Machine Learning is ready!")