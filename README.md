# Real-Time Credit Card Fraud Detection using Kafka, PySpark, and PyTorch

This project streams transactions via Kafka, scores them in real time using a PyTorch model inside Spark Structured Streaming, and flags potential fraud.

## Project Structure
- `data/` – training dataset (`creditcard.csv`)
- `model/` – saved PyTorch model (`fraud_model.pth`)
- `fraud_detection_model_training/train_fraud_model.ipynb` – model training notebook
- `kafka_producer/producer.py` – sends sample transactions to Kafka topic `credit_card_transactions`
- `spark_streaming/spark_job.py` – Spark job consuming from Kafka and applying the model

## Quick start
See `requirements.txt` for dependencies and the repo README for full steps.

