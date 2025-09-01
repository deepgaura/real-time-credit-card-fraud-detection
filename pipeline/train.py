# -*- coding: utf-8 -*-

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Any

from joblib import dump
from sklearn.metrics import classification_report

from config.config import TrainConfig
from core.paths import ensure_dirs
from core.data import load_data_single
from core.preprocess import build_preprocessor
from core.models import candidate_models, grid_search_models
from core.eval import evaluate_and_threshold

log = logging.getLogger(__name__)

def train(cfg: TrainConfig) -> Dict[str, Any]:
    """
    Orchestrates training with support for FAST mode.
    - Subsamples rows early (max_rows)
    - Uses smaller candidate set / grid
    - Uses fewer folds when fast_mode=true
    """
    model_dir, reports_dir = ensure_dirs()

    # 1) Data (+optional subsample)
    X_train, y_train, X_test, y_test, feature_cols = load_data_single(
        cfg.data_path,
        cfg.target,
        cfg.test_size,
        cfg.random_state,
        max_rows=cfg.max_rows,             # <-- fast
    )
    log.info(
        "Loaded data. Train=%s Test=%s | fast_mode=%s max_rows=%s",
        X_train.shape, X_test.shape, cfg.fast_mode, cfg.max_rows
    )

    # Persist feature list
    feature_list_path = model_dir / "feature_list.json"
    feature_list_path.write_text(json.dumps(feature_cols, indent=2), encoding="utf-8")

    # 2) Preprocess
    pre = build_preprocessor(feature_cols)

    # 3) Candidates (fast or full)
    candidates = candidate_models(
        pre,
        cfg.random_state,
        fast=cfg.fast_mode,
        allowed=cfg.fast_models
    )

    # 4) CV folds (fast or full)
    n_splits = cfg.fast_n_splits if cfg.fast_mode else cfg.n_splits

    # 5) Model selection
    leaderboard_df, best_name, best_gs = grid_search_models(
        candidates, X_train, y_train, n_splits, cfg.n_jobs, cfg.random_state
    )
    leaderboard_path = reports_dir / "cv_leaderboard.csv"
    leaderboard_df.to_csv(leaderboard_path, index=False)
    log.info("Selected model=%s (CV Recall=%.4f)", best_name, float(leaderboard_df.iloc[0]['cv_recall']))

    # 6) Evaluate + threshold tuning
    best_model = best_gs.best_estimator_
    metrics_05, metrics_best, probs, ypred = evaluate_and_threshold(best_model, X_test, y_test)

    test_report = {
        "config": asdict(cfg),
        "selected_model": best_name,
        "best_params": best_gs.best_params_,
        "cv_recall": float(leaderboard_df.iloc[0]['cv_recall']),
        "test_metrics_default_threshold_0.5": metrics_05,
        "test_metrics_best_f1_threshold": metrics_best,
    }
    test_report_path = reports_dir / "test_report.json"
    test_report_path.write_text(json.dumps(test_report, indent=2), encoding="utf-8")

    # Classification report (string)
    cls_rep_path = reports_dir / "classification_report.txt"
    cls_rep = classification_report(y_test, ypred, digits=4, zero_division=0)
    cls_rep_path.write_text(cls_rep, encoding="utf-8")

    # 7) Persist artifacts
    model_path = model_dir / "model.pkl"
    dump(best_model, model_path)
    threshold_path = model_dir / "threshold.json"
    threshold_path.write_text(json.dumps({"threshold": metrics_best["threshold"]}), encoding="utf-8")

    log.info("Artifacts saved. model=%s threshold=%s reports_dir=%s", model_path, threshold_path, reports_dir)

    return {
        "model_dir": str(model_dir),
        "reports_dir": str(reports_dir),
        "model_path": str(model_path),
        "feature_list_path": str(feature_list_path),
        "threshold_path": str(threshold_path),
        "leaderboard_path": str(leaderboard_path),
        "test_report_path": str(test_report_path),
        "selected_model": best_name,
        "cv_recall": float(leaderboard_df.iloc[0]['cv_recall']),
        "test_f1_tuned": float(metrics_best["f1"]),
        "test_recall_tuned": float(metrics_best["recall"]),
        "test_precision_tuned": float(metrics_best["precision"]),
    }
