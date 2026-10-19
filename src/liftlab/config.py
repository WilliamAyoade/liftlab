"""Paths, seeds, and documented data sources."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
SQL_DIR = ROOT / "sql"
DB_PATH = DATA_PROC / "liftlab.duckdb"
SUMMARY_PATH = RESULTS_DIR / "summary.json"

CRITEO_FILENAME = "criteo-research-uplift-v2.1.csv.gz"
HILLSTROM_FILENAME = "hillstrom.csv"
CRITEO_PATH = DATA_RAW / CRITEO_FILENAME
HILLSTROM_PATH = DATA_RAW / HILLSTROM_FILENAME

# Criteo AI Lab, unbiased incrementality trial (v2.1).
# Landing page: https://ailab.criteo.com/criteo-uplift-prediction-dataset/
# Documented assignment probability is ~0.85 treated / 0.15 control.
CRITEO_URLS = [
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz",
    "http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz",
]
CRITEO_SOURCE = (
    "Criteo AI Lab — Criteo Uplift Prediction Dataset v2.1 "
    "(http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz). "
    "Randomized incrementality test; 12 anonymized features, treatment, visit, conversion. "
    "Documented treatment ratio ≈ 0.85."
)
CRITEO_P_TREAT = 0.85
CRITEO_FEATURES = [f"f{i}" for i in range(12)]
CRITEO_EXPECTED_ROWS = 13_979_592

# Kevin Hillstrom, MineThatData email experiment, 20 Mar 2008.
# https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html
HILLSTROM_URLS = [
    "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "https://raw.githubusercontent.com/W-Tran/uplift-modelling/master/data/hillstrom/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
]
HILLSTROM_SOURCE = (
    "Kevin Hillstrom, MineThatData E-Mail Analytics and Data Mining Challenge "
    "(http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv). "
    "64,000 customers, three randomly assigned arms (Men's email / Women's email / no email)."
)
HILLSTROM_EXPECTED_ROWS = 64_000
HILLSTROM_P_ARM = 1.0 / 3.0

SEED = 20261019
ALPHA = 0.05
N_BOOT = 400
N_AA_SEQ = 400
N_SEQ_LOOKS = 14
SEQ_SAMPLE_N = 120_000
HTE_TRAIN_N = 250_000
HTE_TEST_N = 80_000
CUPAC_TRAIN_N = 400_000
CUPAC_EVAL_N = 400_000
POWER_SIMS = 250
AA_TEST_SIMS = 400
