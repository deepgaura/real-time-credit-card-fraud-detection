import json
import time
import argparse
import pandas as pd
from kafka import KafkaProducer

def make_producer(bootstrap: str):
    return KafkaProducer(
        bootstrap_servers=bootstrap,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        linger_ms=50,
        acks="all"
    )

def stream_csv(csv_path: str, topic: str, bootstrap: str, sleep_secs: float):
    df = pd.read_csv(csv_path)
    # Features model expects (no Class label)
    feature_cols = ["Amount"] + [f"V{i}" for i in range(1, 29)]
    df = df[feature_cols].astype(float)

    prod = make_producer(bootstrap)
    sent = 0
    try:
        for rec in df.to_dict(orient="records"):
            prod.send(topic, rec)
            sent += 1
            if sleep_secs > 0:
                time.sleep(sleep_secs)
        prod.flush()
        print(f"[PRODUCER] Sent {sent} records to topic={topic}")
    finally:
        prod.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/creditcard.csv")
    ap.add_argument("--topic", default="credit_card_transactions")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--sleep", type=float, default=0.01)  # seconds between messages
    args = ap.parse_args()

    stream_csv(args.csv, args.topic, args.bootstrap, args.sleep)
