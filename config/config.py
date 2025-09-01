# -*- coding: utf-8 -*-

from dataclasses import dataclass
from pathlib import Path
from typing import Union, Optional, List
import yaml

@dataclass
class TrainConfig:
    # Data
    data_path: str = "data/creditcard.csv"
    target: str = "Class"
    test_size: float = 0.2
    random_state: int = 42

    # CV / compute
    n_splits: int = 5
    n_jobs: int = -1
    log_level: str = "INFO"

    # Fast mode toggles
    fast_mode: bool = False
    max_rows: int = 0                    # 0 = use all rows
    fast_n_splits: int = 3
    fast_models: Optional[List[str]] = None  # e.g. ["baseline_rf", "class_weight_rf"]

def load_config(path: Union[str, Path]) -> TrainConfig:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    # Merge with defaults
    return TrainConfig(**{**TrainConfig().__dict__, **data})
