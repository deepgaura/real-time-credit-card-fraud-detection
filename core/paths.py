# -*- coding: utf-8 -*-

from pathlib import Path
import logging

log = logging.getLogger(__name__)

def ensure_dirs():
    model_dir = Path("model")
    reports_dir = Path("reports")
    try:
        model_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        log.error("Failed to create output directories: %s", e, exc_info=True)
        raise
    return model_dir, reports_dir
