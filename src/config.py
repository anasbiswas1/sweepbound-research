"""Central config. Import paths, constants and seed namespaces from here; never hardcode them in notebooks."""
import os
from pathlib import Path

PROJECT = "SWEEPBOUND"
REPO_NAME = "sweepbound-research"
GH_USER = "anasbiswas1"

DRIVE_ROOT = Path(os.environ.get("SWEEPBOUND_DRIVE_ROOT", "/content/drive/MyDrive/SWEEPBOUND_Research"))
REPO_DIR = Path(os.environ.get("SWEEPBOUND_REPO_ROOT", str(DRIVE_ROOT / REPO_NAME)))
SECRETS = DRIVE_ROOT / ".secrets"

NOTEBOOKS = REPO_DIR / "notebooks"
SRC = REPO_DIR / "src"
REPORTS = REPO_DIR / "reports"
FIGURES = REPO_DIR / "figures"
DOCS = REPO_DIR / "docs"
TESTS = REPO_DIR / "tests"
DATA = REPO_DIR / "data"                 # gitignored: images, score caches and mission stores
DATASETS = DRIVE_ROOT / "datasets"       # raw downloads live outside the repository and are reused across clones

# ---------------------------------------------------------------- versions
SUITE_VERSION = 0                        # notebook 00: layout and configuration only

# ---------------------------------------------------------------- datasets (plan v1, Section 5.1)
# role: "main" (calibration and test pools), "paired" (same person seen by scout and verifier), "shift" (test only).
DATASET_SPECS = {
    "seadronessee": {"role": "main", "paired": True, "altitude": "per_frame", "modality": "rgb",
                     "url": "https://seadronessee.cs.uni-tuebingen.de"},
    "wisard":       {"role": "main", "paired": True, "altitude": "to_confirm", "modality": "rgb+thermal",
                     "url": "https://sites.google.com/uw.edu/wisard/"},
    "mobdrone":     {"role": "shift", "paired": False, "altitude": "band", "modality": "rgb",
                     "url": "https://zenodo.org/records/5996890"},
    "afo":          {"role": "shift", "paired": False, "altitude": "none", "modality": "rgb",
                     "url": "https://www.kaggle.com/datasets/jangsienicajzkowy/afo-aerial-dataset-of-floating-objects"},
    "heridal":      {"role": "shift", "paired": False, "altitude": "none", "modality": "rgb",
                     "url": "http://ipsar.fesb.unist.hr/HERIDAL%20database.html"},
    "nomad":        {"role": "occlusion", "paired": False, "altitude": "band", "modality": "rgb",
                     "url": "to confirm in notebook 01 (WACV 2024 paper, arXiv:2309.09518)"},
}
SPLIT_BY = ("video", "location")         # calibration, development and test never share a video or a location
SPLIT_FRACTIONS = {"development": 0.3, "calibration": 0.35, "test": 0.35}

# ---------------------------------------------------------------- cells, footprints and bins (plan v1, Section 4.2)
CAMERA_HFOV_DEG = 84.0                   # horizontal field of view used for the footprint model
SENSOR_WIDTH_PX = 3840                   # pixels across the frame used for the GSD model
ALT_BANDS_M = ((5.0, 30.0), (30.0, 60.0), (60.0, 100.0), (100.0, 260.0))   # altitude bins from telemetry
LUM_BANDS = ((0, 60), (60, 120), (120, 256))                                 # mean frame luminance, 0 to 255
SCOUT_ALT_BAND = 2                       # index into ALT_BANDS_M: scouts fly in (60, 100] m by default
VERIFIER_ALT_BAND = 0                    # verifiers fly in (5, 30] m
MODALITIES = ("rgb", "thermal")
AGENT_TYPES = ("scout_rgb", "verifier_rgb", "verifier_thermal")

# ---------------------------------------------------------------- mission simulator (plan v1, Section 5.3)
GRID = (40, 40)                          # cells per mission; cell size is the scout footprint
PERSONS_PER_MISSION = (1, 6)             # inclusive range of people placed per mission
PRIOR_KINDS = ("uniform", "clustered")   # presence prior pi_c used to place people and to order second looks
SCOUT_SPEED_MPS = 10.0
VERIFIER_SPEED_MPS = 6.0
VERIFIER_DWELL_S = 8.0                   # seconds spent on one second look
N_SCOUTS = 2
N_VERIFIERS = {"verifier_rgb": 2, "verifier_thermal": 1}
VERIFIER_BUDGET_S = 900.0                # flight seconds per verifier per mission
IOU_MATCH = 0.3                          # a detection matches a person box at this IoU or above

# ---------------------------------------------------------------- certificate (plan v1, Sections 4.4 to 4.8)
ALPHAS = (0.02, 0.05, 0.10)
LAMBDA_GRID = tuple(round(x, 4) for x in [i / 1000 for i in range(1, 100)] + [i / 100 for i in range(10, 101)])
LAMBDA_0 = 0.05                          # development level used by the allocation; the certificate uses lambda hat
N_MIN_CALIBRATION_MISSIONS_PER_BIN = 200 # below this a bin is refused ("not cleared: no calibration")
LTT_DELTA = 0.05                         # failure probability of the high-probability (Learn-then-Test) variant
TAU_S = None                             # candidate threshold; set on development data in notebook 03

# ---------------------------------------------------------------- mission counts (plan v1, Section 7.3)
N_DEVELOPMENT_MISSIONS = 2000
N_CALIBRATION_MISSIONS = 1000            # per alpha
N_TEST_MISSIONS = 5000
N_SMALL_INSTANCES = 200                  # 10 x 10 instances for the exact allocator reference
SMALL_GRID = (10, 10)

# ---------------------------------------------------------------- baselines (plan v1, Section 5.4)
BASELINES = ("B0_visited_clear", "B1_bayes_assumed_pod", "B2_low_lawnmower", "B3_high_then_verify_fixed",
             "B4_platt_pod", "B5_single_uav_crc", "B6_greedy_lowest_score", "B7_exact_allocator", "B8_llm_only")
ASSUMED_POD = 0.8                        # B1 constant POD

# ---------------------------------------------------------------- seed namespaces (never reuse across stages)
NS_FIXTURE = 11
NS_DEV = 101
NS_CALIBRATION = 202
NS_TEST = 303
NS_SHIFT = 404
NS_ABLATION = 505
NS_LLM = 606

FIGURE_DPI = 600
