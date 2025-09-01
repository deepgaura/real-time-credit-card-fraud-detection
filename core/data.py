# -*- coding: utf-8 -*-

from typing import List, Tuple
import logging
import pandas as pd
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)

def load_data_single(
    data_path: str,
    target: str = "Class",
    test_size: float = 0.2,
    random_state: int = 42,
    max_rows: int = 0,                       # NEW: subsample for speed
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, List[str]]:
    """
    Load Kaggle creditcard.csv (Time, V1..V28, Amount, Class).
    Drops duplicates, optionally subsamples rows for speed, uses Amount+V1..V28.
    Returns X_train, y_train, X_test, y_test, feature_cols.
    """
    try:
        df = pd.read_csv(data_path)
    except Exception as e:
        log.error("Failed to read data at %s: %s", data_path, e, exc_info=True)
        raise

    if target not in df.columns:
        raise KeyError(f"Target '{target}' not in columns: {list(df.columns)[:10]}...")

    df = df.drop_duplicates().reset_index(drop=True)

    # Optional subsample BEFORE split (fast mode)
    if max_rows and len(df) > max_rows:
        log.info("Subsampling dataset to %d rows for fast mode (from %d).", max_rows, len(df))
        df = df.sample(n=max_rows, random_state=random_state).reset_index(drop=True)

    feature_cols: List[str] = (["Amount"] if "Amount" in df.columns else []) + [f"V{i}" for i in range(1, 29)]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing[:5]} ...")

    X = df[feature_cols].astype("float32")
    y = df[target].astype(int)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, stratify=y, test_size=test_size, random_state=random_state
        )
    except Exception as e:
        log.error("Train/test split failed: %s", e, exc_info=True)
        raise

    return X_train, y_train, X_test, y_test, feature_cols
