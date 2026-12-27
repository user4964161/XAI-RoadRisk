"""One-command end-to-end pipeline runner: download -> preprocess -> train -> explainability."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.download import download_all
from src.data.preprocess import build_dataset
from src.explainability.xai import run_explainability_pipeline
from src.models.train import run_training
from src.utils.config import load_config
from src.utils.logger import get_logger

LOGGER = get_logger("pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run XAI-RoadRisk end-to-end pipeline.")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading raw datasets.")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip ablation experiments.")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw data even if cached.")
    args = parser.parse_args()

    cfg = load_config()
    if not args.skip_download:
        LOGGER.info("=== STEP 1/4: Data Collection (Chicago Crashes + Open-Meteo + OSMnx) ===")
        download_all(cfg, force=args.force_download)

    LOGGER.info("=== STEP 2/4: Preprocessing & Leakage-Free Feature Engineering ===")
    build_dataset(cfg)

    LOGGER.info("=== STEP 3/4: Model Training (5 Models + MC Dropout + Ablations) ===")
    run_training(cfg, run_ablation=not args.skip_ablation)

    LOGGER.info("=== STEP 4/4: Explainable AI (SHAP + Integrated Gradients + Validation) ===")
    run_explainability_pipeline(cfg)

    LOGGER.info("=== PIPELINE COMPLETE ===")


if __name__ == "__main__":
    main()
