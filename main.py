#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import logging
import sys
import traceback
from pathlib import Path

from config.config import load_config
from pipeline.train import train
from utils.logging_utils import setup_logging

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fraud model trainer (entrypoint).")
    p.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML config file.",
    )
    return p.parse_args()

def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    setup_logging(level=cfg.log_level)

    log = logging.getLogger(__name__)
    log.info("Starting training with config=%s", args.config)

    try:
        artifacts = train(cfg)

        # Save a copy of the config in reports/
        reports_dir = Path(artifacts["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.joinpath("run_config.yaml").write_text(Path(args.config).read_text(encoding="utf-8"))

        log.info("Training pipeline completed. Model: %s", artifacts["model_path"])
    except Exception as e:
        log.error("Fatal error: %s", e)
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
