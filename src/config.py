from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"

OUTPUTS_DIR = BASE_DIR / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FORECASTS_DIR = OUTPUTS_DIR / "forecasts"

# One ready merged CSV
MERGED_RAW_PATH = RAW_DIR / "2000_2026_WB_USGS.csv"

# Outputs
ALMATY_EVENTS_PATH = INTERIM_DIR / "almaty_events_2000_2026.csv"
DAILY_DATASET_PATH = PROCESSED_DIR / "almaty_daily_dataset_2000_2026.csv"

METRICS_PATH = MODELS_DIR / "model_metrics_all_experiments_2000_2026.csv"
FINAL_MODEL_PATH = MODELS_DIR / "final_model.joblib"
FINAL_CONFIG_PATH = MODELS_DIR / "final_config.json"

FEATURE_IMPORTANCE_PATH = TABLES_DIR / "best_model_feature_importance.csv"
FORECAST_PATH = FORECASTS_DIR / "forecast_apr2026_jan2027.csv"

# Almaty region bounding box
LAT_MIN = 41.5
LAT_MAX = 45.5
LON_MIN = 74.0
LON_MAX = 81.5

# Study period
START_DATE = "2000-01-01"
END_DATE = "2026-03-31"

# Forecast period
FORECAST_START = "2026-04-01"
FORECAST_END = "2027-01-31"

ROLLING_WINDOWS = [1, 7, 30, 90]

EXPERIMENTS = {
    "exp1_m5_h7": {"target_mag": 5.0, "horizon_days": 7},
    "exp2_m4_5_h7": {"target_mag": 4.5, "horizon_days": 7},
    "exp3_m5_h14": {"target_mag": 5.0, "horizon_days": 14},
}

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_STATE = 42

BASE_FEATURES = [
    "n_events",
    "mag_max",
    "mag_sum",
    "depth_sum",
    "n_m4",
    "n_m5",
]

MANUAL_EXTRA_FEATURES = [
    "days_since_last_event",
    "days_since_last_m4",
    "days_since_last_m5",
    "ratio_events_7_30",
    "ratio_events_30_90",
    "ratio_m4_7_30",
    "ratio_m5_7_30",
]


# -----------------------------
# Orange export paths
# -----------------------------
ORANGE_EXP1_PATH = OUTPUTS_DIR / "orange_Exp1_M5_H7.csv"
ORANGE_EXP2_PATH = OUTPUTS_DIR / "orange_Exp2_M4p5_H7.csv"
ORANGE_EXP3_PATH = OUTPUTS_DIR / "orange_Exp3_M5_H14.csv"
ORANGE_ALL_PATH = OUTPUTS_DIR / "orange_ALL_experiments.csv"