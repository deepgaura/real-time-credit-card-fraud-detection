# -*- coding: utf-8 -*-

from typing import Dict, Tuple, Optional, List
import logging
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import TomekLinks
from imblearn.combine import SMOTETomek

log = logging.getLogger(__name__)

def candidate_models(
    pre,
    rs: int,
    fast: bool = False,
    allowed: Optional[List[str]] = None
) -> Dict[str, Tuple[ImbPipeline, dict]]:
    """
    Build candidate pipelines and an accompanying param grid.
    In fast mode we restrict to quicker models and a tiny grid.
    """
    rf = RandomForestClassifier(n_estimators=100, random_state=rs)
    rf_bal = RandomForestClassifier(n_estimators=100, random_state=rs, class_weight="balanced")

    all_models = {
        "baseline_rf": ImbPipeline([("pre", pre), ("clf", rf)]),
        "random_oversampling_rf": ImbPipeline([("pre", pre), ("ros", RandomOverSampler(random_state=rs)), ("clf", rf)]),
        "smote_rf": ImbPipeline([("pre", pre), ("smote", SMOTE(random_state=rs)), ("clf", rf)]),
        "smote_tomek_rf": ImbPipeline([("pre", pre), ("smote_tomek", SMOTETomek(tomek=TomekLinks())), ("clf", rf)]),
        "class_weight_rf": ImbPipeline([("pre", pre), ("clf", rf_bal)]),
    }

    if fast:
        names = allowed or ["baseline_rf", "class_weight_rf"]
        grid = {"clf__n_estimators": [50, 100], "clf__max_depth": [6, None]}
    else:
        names = list(all_models.keys())
        grid = {"clf__n_estimators": [100, 200, 400], "clf__max_depth": [6, 10, 14, None]}

    models = {name: all_models[name] for name in names}
    return {name: (pipe, grid) for name, pipe in models.items()}

def grid_search_models(
    candidates: Dict[str, Tuple[ImbPipeline, dict]],
    X_train, y_train,
    n_splits: int,
    n_jobs: int,
    rs: int
):
    """
    Run GridSearchCV over candidates scored by Recall.
    Returns leaderboard dataframe, best model name, and fitted GridSearchCV.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rs)
    leaderboard, best_name, best_gs, best_score = [], None, None, -1.0

    for name, (pipe, param_grid) in candidates.items():
        log.info("GridSearch for model: %s", name)
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="recall",
            cv=cv,
            n_jobs=n_jobs,
            refit=True,
            verbose=0,  # quieter; set to 1 if you want per-fit logs
        )
        gs.fit(X_train, y_train)
        score = float(gs.best_score_)
        leaderboard.append({"model": name, "best_params": gs.best_params_, "cv_recall": score})
        log.info("Model %s best recall=%.4f params=%s", name, score, gs.best_params_)
        if score > best_score:
            best_name, best_gs, best_score = name, gs, score

    leaderboard_df = pd.DataFrame(leaderboard).sort_values("cv_recall", ascending=False)
    return leaderboard_df, best_name, best_gs
