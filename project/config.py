"""Protocol constants fixed before evaluation and default workspace paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_A = ROOT / "data" / "raw" / "mendeley_ms"
RAW_B = ROOT / "data" / "raw" / "isbi2015"
CACHE = ROOT / "data" / "processed"
RUN = ROOT / "results" / "sep"
SEED = 2026
SIZE = 256
BRAIN_P99_FRACTION = 0.12
MIN_BRAIN_SLICE_FRACTION = 0.05
MIN_GT_REGION = 1
PREPROCESS_VERSION = 1
SMALL_LIMIT, MEDIUM_LIMIT = 20, 100
REGION_IOU = 0.10
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
SEG_THRESHOLDS = tuple(tick / 20 for tick in range(1, 20))
POST_AREAS = (1, 4, 8)
CLASSICAL_Z = (1.25, 1.75, 2.25, 2.75, 3.25)
CAM_BIN_THRESHOLDS = (0.30, 0.50, 0.70)
CAM_FOCAL_THRESHOLDS = (0.25, 0.40, 0.55, 0.70)
REVIEW_BUDGET = 0.10
TOP_FRACTION = 0.01
BOOTSTRAPS = 1000
SANITY_POSITIVES = 64
