"""Centralized project directory paths for coc-fbsm-ai."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
ENGINE_DIR = Path(os.environ.get("COC_ENGINE_DIR") or (ROOT / "NathanNT-engine"))
LAYOUTS_DIR = ROOT / "layouts"
DATASETS_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results"
