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
DATA = REPO_DIR / "data"                 # gitignored: score caches, indexes, models and mission stores
FIXTURE = os.environ.get("SWEEPBOUND_FIXTURE") == "1"   # fixture mode: small synthetic stand-ins for the raw datasets
SCRATCH = Path(os.environ.get("SWEEPBOUND_SCRATCH", "/content/scratch"))          # fast local disk, rebuilt each session
ARCHIVES = (DATA / "fixture_datasets") if FIXTURE else (DRIVE_ROOT / "datasets")   # archives and videos persist on Drive
DATASETS = ARCHIVES if FIXTURE else (SCRATCH / "datasets")   # extracted images live on the local disk (amendment 4): Drive
                                                             # writes tens of thousands of small files at a few per second

# ---------------------------------------------------------------- versions
SUITE_VERSION = 6                        # amendments 8 to 11: evidence-ratio statistic, per-person pairs, verifier budget, detectors trained on the development split, stratified split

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
SPLIT_FRACTIONS = {"development": 0.5, "calibration": 0.25, "test": 0.25}   # amendment 10: the detectors train on the development
                                                                             # groups alone, so that split carries the training flights
DETECTOR_TRAIN_SPLIT = "development"     # amendment 10: no calibration or test flight is ever seen by a detector in training
TRAINING_RECIPE = "dev_split_v11_stratified"   # changes when the training rule or the split changes; a stored run with another recipe is retrained
MOBDRONE_FRAME_STRIDE = 10               # frames at 30 fps are near-duplicates: one annotated frame in ten is indexed

# ---------------------------------------------------------------- detectors (plan v1, Section 5.2)
DETECTOR = {                             # production values; fixture mode shrinks them below
    "base": "yolo11s.pt",                # pretrained weights fetched by ultralytics
    "imgsz": 1280,                       # long side of the training copies and of inference
    "epochs": 12,
    "batch": -1,                         # auto batch on the assigned GPU
    "val_frac": 0.2,                     # share of groups (videos, flights) held out for detector validation
    "max_train": 8000,                   # per detector; groups-first split so no video is on both sides
    "max_val": 1500,
    "infer_batch": 16,
    "conf": 0.001,                       # every detection above this score goes into the cache
}
DETECTOR_SETS = {                        # detector name -> (datasets, modality) it is trained on
    "scout_rgb": (("seadronessee", "wisard", "mobdrone"), "rgb"),
    "verifier_thermal": (("wisard",), "thermal"),
}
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
N_VERIFIERS = {"verifier_rgb": 2, "verifier_thermal": 2}   # amendment 9: two verifiers of either kind, so the auction has bidders and an agent can be lost
VERIFIER_BUDGET_RATIO = 1.0              # amendment 8: each verifier flies as long as the scout pass of the mission's grid
                                         # (the earlier fixed 900 s bought about 17 looks on 1,600 cells)
SMALL_INSTANCE_BUDGET_S = 315.0          # flight seconds per verifier on the 10 x 10 allocation instances of gate G2 and claim C4
IOU_MATCH = 0.3                          # a detection matches a person box at this IoU or above

# ---------------------------------------------------------------- pools and bins (amendment 2)
N_MIN_POSITIVES_PER_BIN = 200            # a bin with fewer calibration positives is refused (no certificate)
N_MIN_PAIRS_PER_CELL = 50                # fewer paired looks in a conditioning cell: no second-look gain claimed there
TRUTH_NEIGHBOURS = 25                    # amendment 7: a simulated verifier score for a present person is drawn from the
                                         # 25 paired looks of the mission's own split whose scout score is nearest to s
SCOUT_SCORE_BANDS = ((0.0, 1e-9), (1e-9, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.0001))   # amendment 10: the exact zero (no detection at all)
                                                                                       # is its own band; detections start at confidence 0.001
VERIFIER_SCORE_BANDS = ((0.0, 0.2), (0.2, 0.45), (0.45, 0.7), (0.7, 1.0001))   # verifier score parts after the exact zero (amendment 9)
EVIDENCE_BINS = 24                       # amendment 9: parts of the scout score range after the exact zero, equal shares of empty frames
EVIDENCE_SMOOTH = 0.5                    # pseudo-count added to every part of the evidence tables
PEOPLE_PROFILES = (1, 3, 6)              # fixed number of people per mission profile (amendment 2.2)
PAIR_SAMPLES_PER_TRACK = 20              # at most this many high/low frame pairs per tracked person

# ---------------------------------------------------------------- certificate (plan v1, Sections 4.4 to 4.8; amendment 2)
FA_TARGET = 0.02                         # candidate threshold tau: at most this share of the negative pool scores above it
SAME_CAMERA_GAPS = (1, 5, 20)             # amendment 13: labelled-frame gaps of the same-camera second look (5 is the one run)
SAME_CAMERA_GAP = 5
DRIFT_FLIGHT_QUANTILE = 0.95              # amendment 13: the flight-level drift threshold is this quantile of ordinary between-flight distances
DRIFT_FLIGHT_SPLITS = 50                  # random half-splits of the development flights behind that quantile
DRIFT_FLIGHT_SIZES = (100, 200, 400, 800, 1600)   # empty-cell counts at which the threshold is tabulated (interpolated between)
DRIFT_LEVEL = 0.01                       # two-sample test level for the in-flight drift check on empty cells (amendment 2.6)
DRIFT_MIN_CELLS = 30                     # fewer empty cells than this: no drift test for that bin in that mission
ALPHAS = (0.02, 0.05, 0.10)
LAMBDA_GRID = tuple(round(0.005 * (20.0 / 0.005) ** (i / 239.0), 5) for i in range(240))   # evidence levels, geometric 0.005 to 20 (amendment 9)
LAMBDA_0_ALPHA = 0.05                    # the development level lambda_0 of a scenario is its scout-only CRC level at this alpha on
                                         # the development missions (notebook 03); the allocation uses lambda_0, the certificate lambda hat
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
ASSUMED_POD_BY_BAND = (0.9, 0.8, 0.6, 0.4)   # B1 altitude-table variant, one POD per altitude band
B0_CONFIDENCE = 0.25                     # B0 and B3: a cell is "clear" when no detection reaches this confidence
B3_REVISIT_SCORE = 0.10                  # B3: cells whose scout score reaches this are re-looked at low altitude
B3_CLEAR_CONFIDENCE = 0.25               # B3: a re-looked cell is "clear" when the verifier score is below this

# ---------------------------------------------------------------- language front end (plan v1, Section 4.9; Tier 2)
LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"   # local open model, no paid calls; falls back to the 3B model when memory is short
LLM_FALLBACK_MODEL = "Qwen/Qwen2.5-3B-Instruct"
LLM_EPSILON = 0.10                       # conformal level of the question rule: the true option is in the set 90 in 100 times
N_OPERATOR_INSTRUCTIONS = 300            # test instructions for claim D1
N_LLM_CALIBRATION_INSTRUCTIONS = 120     # labelled instructions that set the conformal threshold
N_B8_MISSIONS = 100                      # small missions for the LLM-only planner baseline

# ---------------------------------------------------------------- seed namespaces (never reuse across stages)
NS_FIXTURE = 11
NS_DEV = 101
NS_CALIBRATION = 202
NS_TEST = 303
NS_SHIFT = 404
NS_ABLATION = 505
NS_LLM = 606

FIGURE_DPI = 600

# ---------------------------------------------------------------- fixture mode overrides (small, fast, same code paths)
if FIXTURE:
    DETECTOR.update({"base": "yolov8n.pt", "imgsz": 256, "epochs": 1, "batch": 4, "max_train": 40, "max_val": 12,
                     "infer_batch": 4})
    GRID = (10, 10)
    N_DEVELOPMENT_MISSIONS, N_CALIBRATION_MISSIONS, N_TEST_MISSIONS, N_SMALL_INSTANCES = 60, 40, 40, 6
    N_MIN_POSITIVES_PER_BIN, N_MIN_PAIRS_PER_CELL, N_MIN_CALIBRATION_MISSIONS_PER_BIN = 3, 2, 8
    TRUTH_NEIGHBOURS = 5
    DRIFT_MIN_CELLS = 10                 # the fixture flights hold 20 frames: lets the flight-level threshold be exercised offline
    EVIDENCE_BINS = 6
    N_OPERATOR_INSTRUCTIONS, N_LLM_CALIBRATION_INSTRUCTIONS, N_B8_MISSIONS = 24, 16, 6
