# spark_streaming/spark_job.py
#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import argparse
from pathlib import Path
import warnings

import joblib
import pandas as pd

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import MapType, StringType


# ---- Spark bootstrap ---------------------------------------------------------
def _pick_kafka_package():
    """
    PySpark 4.0.0 uses Scala 2.13.
    Use a single, valid coordinate to avoid Ivy failing on non-existent fallbacks.
    You can override via env: SPARK_KAFKA_COORD="org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.0"
    """
    return os.getenv("SPARK_KAFKA_COORD", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.0")


import sys
from pyspark.sql import SparkSession

def build_spark(app_name="FraudScoring"):
    py = sys.executable  # <-- uses the current venv python.exe reliably
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        # make Spark use THIS venv's Python for driver & workers
        .config("spark.pyspark.driver.python", py)
        .config("spark.pyspark.python", py)
        # pull the Kafka connector for Spark 4.0 + Scala 2.13
        .config("spark.jars.packages",
                "org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.0")
        # keep things light
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.streaming.forceDeleteTempCheckpointLocation", "true")
        .getOrCreate()
    )

# ---- Model artifacts ---------------------------------------------------------
def read_artifacts(model_dir: str):
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / "model.pkl")
    threshold = json.loads((model_dir / "threshold.json").read_text())["threshold"]
    features = json.loads((model_dir / "feature_list.json").read_text())
    return model, threshold, features


# ---- Main streaming job ------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="localhost:9092", help="Kafka bootstrap servers")
    ap.add_argument("--topic", default="credit_card_transactions", help="Source topic")
    ap.add_argument("--output_topic", default="scored_fraud", help="Sink topic for scored json")
    ap.add_argument("--checkpoint", default="reports/spark_ckpt", help="Checkpoint dir for sink")
    ap.add_argument("--model_dir", default="model", help="Folder with model.pkl/threshold.json/feature_list.json")
    ap.add_argument("--output_console", action="store_true", help="Also print scored rows to console")
    args = ap.parse_args()

    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    # Load trained artifacts
    model, threshold, features = read_artifacts(args.model_dir)
    bc_model = spark.sparkContext.broadcast(model)
    bc_thr = spark.sparkContext.broadcast(float(threshold))
    bc_feats = spark.sparkContext.broadcast(list(features))

    # Kafka source (value is a JSON string produced by producer.py)
    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", args.topic)
        .option("startingOffsets", "latest")
        .load()
    )

    # Parse incoming JSON into columns (string map -> typed doubles)
    raw_str = raw.select(F.col("value").cast("string").alias("value"))
    parsed = raw_str.select(F.from_json("value", MapType(StringType(), StringType())).alias("m"))

    for c in bc_feats.value:
        parsed = parsed.withColumn(c, F.col("m").getItem(c).cast("double"))

    df = parsed.select(*[F.col(c) for c in bc_feats.value])

    # Pandas UDF for probability scoring
    from pyspark.sql.functions import pandas_udf

    from pyspark.sql.functions import pandas_udf

    @pandas_udf("double")
    def predict_proba_udf(*cols: pd.Series) -> pd.Series:
        # Build a DataFrame with the exact feature names your model expects
        X = pd.concat(cols, axis=1)
        X.columns = list(bc_feats.value)
        # (optional but safe) ensure numeric dtype
        X = X.astype("float64")
        # IMPORTANT: pass the DataFrame, NOT X.values
        probs = bc_model.value.predict_proba(X)[:, 1]
        return pd.Series(probs)

    scored = (
        df.withColumn("prob", predict_proba_udf(*[F.col(c) for c in bc_feats.value]))
          .withColumn("is_fraud_pred", (F.col("prob") >= F.lit(bc_thr.value)).cast("int"))
    )

    # Optional: print to console while testing
    queries = []
    if args.output_console:
        q_console = (
            scored.writeStream.outputMode("append")
            .format("console")
            .option("truncate", "false")
            .start()
        )
        queries.append(q_console)

    # Sink to Kafka as JSON (value-only)
    out_json = scored.select(
        F.to_json(F.struct(*[F.col(c) for c in bc_feats.value], "prob", "is_fraud_pred")).alias("value")
    )
    q_kafka = (
        out_json.writeStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("topic", args.output_topic)
        .option("checkpointLocation", args.checkpoint)
        .outputMode("append")
        .start()
    )
    queries.append(q_kafka)

    # Wait for termination
    for q in queries:
        q.awaitTermination()


if __name__ == "__main__":
    # winutils/Hadoop native warnings are harmless in local mode
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
