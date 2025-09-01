# -*- coding: utf-8 -*-

from typing import Dict, Tuple
import logging
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_curve,
    average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, accuracy_score
)

log = logging.getLogger(__name__)

def evaluate_and_threshold(model, X_test, y_test) -> Tuple[Dict, Dict, np.ndarray, np.ndarray]:
    """
    Computes metrics at 0.5 and at the best F1 threshold (swept from PR curve).
    Returns (metrics_default, metrics_best, probs, y_pred_best).
    """
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        mn, mx = scores.min(), scores.max()
        probs = (scores - mn) / (mx - mn + 1e-9)
    else:
        probs = model.predict(X_test).astype(float)

    # Default threshold 0.5
    y05 = (probs >= 0.5).astype(int)
    metrics_default = {
        "precision": precision_score(y_test, y05, zero_division=0),
        "recall": recall_score(y_test, y05, zero_division=0),
        "f1": f1_score(y_test, y05, zero_division=0),
        "accuracy": accuracy_score(y_test, y05),
        "roc_auc": roc_auc_score(y_test, probs),
        "ap": average_precision_score(y_test, probs),
        "confusion_matrix": confusion_matrix(y_test, y05).tolist(),
    }

    # Threshold sweep for best F1
    prec, rec, thr = precision_recall_curve(y_test, probs)
    f1s = (2 * prec * rec) / (prec + rec + 1e-12)
    best_idx = int(np.nanargmax(f1s))
    best_thr = float(thr[best_idx - 1]) if best_idx > 0 and best_idx - 1 < len(thr) else 0.5
    ybest = (probs >= best_thr).astype(int)

    metrics_best = {
        "precision": precision_score(y_test, ybest, zero_division=0),
        "recall": recall_score(y_test, ybest, zero_division=0),
        "f1": f1_score(y_test, ybest, zero_division=0),
        "accuracy": accuracy_score(y_test, ybest),
        "roc_auc": roc_auc_score(y_test, probs),
        "ap": average_precision_score(y_test, probs),
        "confusion_matrix": confusion_matrix(y_test, ybest).tolist(),
        "threshold": best_thr,
    }

    log.debug("Threshold tuning: best_thr=%.4f, best_f1=%.4f", best_thr, metrics_best["f1"])
    return metrics_default, metrics_best, probs, ybest
