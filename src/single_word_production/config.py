"""Centralized configuration for paths and parameters.

Priority: CLI args > Environment variables > Defaults below.
Set environment variables to avoid passing paths every time:
    export SWPD_BIDS_PATH=/path/to/iBIDS
    export SWPD_FEATURES_PATH=/path/to/features
    export SWPD_RESULTS_PATH=/path/to/results
"""

import os
from pathlib import Path

# --- Paths (override via environment variables or CLI args) ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BIDS_PATH = Path(os.environ.get("SWPD_BIDS_PATH", PROJECT_ROOT / "SingleWordProductionDutch-iBIDS"))
DEFAULT_FEATURES_PATH = Path(os.environ.get("SWPD_FEATURES_PATH", PROJECT_ROOT / "features"))
DEFAULT_RESULTS_PATH = Path(os.environ.get("SWPD_RESULTS_PATH", PROJECT_ROOT / "results"))

# --- Signal processing parameters ---
WINDOW_LENGTH = 0.05  # seconds
FRAMESHIFT = 0.01  # seconds
MODEL_ORDER = 4
STEP_SIZE = 5

# --- Audio parameters ---
EEG_SAMPLE_RATE = 1024
AUDIO_SAMPLE_RATE_ORIGINAL = 48000
TARGET_AUDIO_SAMPLE_RATE = 16000

# --- Reconstruction parameters ---
NUM_FOLDS = 10
NUM_PCA_COMPONENTS = 50
NUM_MEL_FILTERS = 23
NUM_RANDOM_PERMUTATIONS = 1000

# --- Participants ---
PARTICIPANT_IDS = [f"sub-{i:02d}" for i in range(1, 11)]
