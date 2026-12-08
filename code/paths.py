"""Dataset, configuration, and output locations."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA_ROOT = Path(os.environ.get("PIPOD_DATA_ROOT", PROJECT / "data")).expanduser().resolve()
CACHE_DIR = Path(os.environ.get("PIPOD_CACHE_DIR", DATA_ROOT / "short")).expanduser().resolve()
DYNAMIC_DATA = DATA_ROOT / "dynamic"
COOLANT_CSV = DYNAMIC_DATA / "coolant.csv"
CONFIG_DIR = PROJECT / "config"
RESULTS_DIR = Path(os.environ.get("PIPOD_RESULTS_DIR", PROJECT / "results/evaluation")).expanduser().resolve()
BASELINE_DIR = Path(os.environ.get("PIPOD_BASELINE_DIR", PROJECT / "results/benchmark")).expanduser().resolve()
