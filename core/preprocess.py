# -*- coding: utf-8 -*-

import logging
from typing import List
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)

def build_preprocessor(feature_cols: List[str]) -> ColumnTransformer:
    """
    Scale 'Amount' if present; pass through PCA columns.
    """
    scale_cols = [c for c in feature_cols if c.lower() == "amount"]
    transformers = []
    if scale_cols:
        transformers.append(("scale_amount", StandardScaler(), scale_cols))

    pre = ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",
        verbose_feature_names_out=False
    )
    log.debug("Preprocessor created. Scale cols: %s", scale_cols)
    return pre
