import json
from pathlib import Path

import joblib
import pandas as pd

from config import (
    ALMATY_EVENTS_PATH,
    BASE_FEATURES,
    DAILY_DATASET_PATH,
    END_DATE,
    EXPERIMENTS,
    FEATURE_IMPORTANCE_PATH,
    FINAL_CONFIG_PATH,
    FINAL_MODEL_PATH,
    FORECAST_END,
    FORECAST_PATH,
    FORECAST_START,
    FORECASTS_DIR,
    INTERIM_DIR,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    MANUAL_EXTRA_FEATURES,
    MERGED_RAW_PATH,
    METRICS_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DIR,
    ROLLING_WINDOWS,
    START_DATE,
    TABLES_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    ORANGE_EXP1_PATH,
    ORANGE_EXP2_PATH,
    ORANGE_EXP3_PATH,
    ORANGE_ALL_PATH,
)
from data_loading import load_merged_earthquake_data
from evaluation import calculate_metrics, find_best_threshold, get_feature_importance
from feature_engineering import build_feature_table
from forecasting import make_forecast_table
from modeling import get_models, split_train_val_test_by_time
from preprocessing import add_date_column, basic_event_report, clean_events, filter_by_region, remove_duplicates
from target_building import build_binary_target



def ensure_directories():
    for path in [
        RAW_DIR,
        INTERIM_DIR,
        PROCESSED_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        TABLES_DIR,
        FORECASTS_DIR,
    ]:
        Path(path).mkdir(parents=True, exist_ok=True)


def build_feature_columns(df: pd.DataFrame) -> list[str]:
    feature_cols = list(BASE_FEATURES)

    rolling_prefixes = [
        "n_events_",
        "mag_max_",
        "mag_mean_",
        "mag_sum_",
        "depth_mean_",
        "depth_sum_",
        "n_m4_",
        "n_m5_",
    ]

    for col in df.columns:
        if any(col.startswith(prefix) for prefix in rolling_prefixes):
            feature_cols.append(col)

    for col in MANUAL_EXTRA_FEATURES:
        if col in df.columns:
            feature_cols.append(col)

    feature_cols = list(dict.fromkeys(feature_cols))
    feature_cols = [c for c in feature_cols if c in df.columns]
    return feature_cols


def train_and_evaluate_experiment(
    exp_name: str,
    exp_params: dict,
    feature_df: pd.DataFrame,
    events_df: pd.DataFrame,
    feature_cols: list[str],
):
    df_exp = build_binary_target(
        df=feature_df,
        events_df=events_df,
        target_mag=exp_params["target_mag"],
        horizon_days=exp_params["horizon_days"],
    )

    # Remove last horizon rows to avoid incomplete future window
    df_exp = df_exp.iloc[:-exp_params["horizon_days"]].copy()

    train_df, val_df, test_df = split_train_val_test_by_time(
        df_exp,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
    )

    X_train, y_train = train_df[feature_cols], train_df["target"]
    X_val, y_val = val_df[feature_cols], val_df["target"]
    X_test, y_test = test_df[feature_cols], test_df["target"]

    models = get_models(random_state=RANDOM_STATE)

    all_results = []
    best_local = None

    for model_name, model in models.items():
        model.fit(X_train, y_train)

        val_proba = model.predict_proba(X_val)[:, 1]
        best_thr, best_val_f1 = find_best_threshold(y_val, val_proba)

        test_proba = model.predict_proba(X_test)[:, 1]
        metrics = calculate_metrics(y_test, test_proba, best_thr)

        result_row = {
            "experiment_name": exp_name,
            "model_name": model_name,
            "target_mag": exp_params["target_mag"],
            "horizon_days": exp_params["horizon_days"],
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "train_positive_rate": float(y_train.mean()),
            "val_positive_rate": float(y_val.mean()),
            "test_positive_rate": float(y_test.mean()),
            "best_val_f1": float(best_val_f1),
            **metrics,
        }
        all_results.append(result_row)

        if best_local is None or metrics["f1"] > best_local["metrics"]["f1"]:
            best_local = {
                "experiment_name": exp_name,
                "model_name": model_name,
                "params": exp_params,
                "model": model,
                "feature_cols": feature_cols,
                "metrics": metrics,
            }

    return all_results, best_local

def save_orange_exports(feature_df: pd.DataFrame, events_df: pd.DataFrame, feature_cols: list[str]):
    """
    Сохраняет отдельные CSV для Orange по каждому эксперименту
    и один объединённый файл.
    """

    orange_paths = {
        "exp1_m5_h7": ORANGE_EXP1_PATH,
        "exp2_m4_5_h7": ORANGE_EXP2_PATH,
        "exp3_m5_h14": ORANGE_EXP3_PATH,
    }

    orange_frames = []

    for exp_name, exp_params in EXPERIMENTS.items():
        df_exp = build_binary_target(
            df=feature_df.copy(),
            events_df=events_df,
            target_mag=exp_params["target_mag"],
            horizon_days=exp_params["horizon_days"],
        )

        df_exp = df_exp.iloc[:-exp_params["horizon_days"]].copy()

        # Добавим текстовое имя эксперимента
        df_exp["experiment_name"] = exp_name
        df_exp["target_mag"] = exp_params["target_mag"]
        df_exp["horizon_days"] = exp_params["horizon_days"]

        # Оставим date + признаки + target + служебные поля
        orange_cols = ["date"] + feature_cols + ["target", "experiment_name", "target_mag", "horizon_days"]
        orange_df = df_exp[orange_cols].copy()

        # target как текст для Orange иногда удобнее
        orange_df["target"] = orange_df["target"].map({0: "no", 1: "yes"})

        # Сохраняем отдельный файл
        save_path = orange_paths.get(exp_name)
        if save_path is not None:
            orange_df.to_csv(save_path, index=False)
            print(f"Saved Orange file: {save_path}")

        orange_frames.append(orange_df)

    # Общий объединённый файл
    if orange_frames:
        orange_all_df = pd.concat(orange_frames, ignore_index=True)
        orange_all_df.to_csv(ORANGE_ALL_PATH, index=False)
        print(f"Saved combined Orange file: {ORANGE_ALL_PATH}")

def main():
    ensure_directories()

    print("=== STEP 1. Load merged CSV ===")
    events_df = load_merged_earthquake_data(MERGED_RAW_PATH)
    print("Rows before cleaning:", len(events_df))

    print("=== STEP 2. Clean and filter ===")
    events_df = clean_events(events_df)
    events_df = filter_by_region(
        events_df,
        lat_min=LAT_MIN,
        lat_max=LAT_MAX,
        lon_min=LON_MIN,
        lon_max=LON_MAX,
    )
    events_df = remove_duplicates(events_df)
    events_df = add_date_column(events_df)

    report = basic_event_report(events_df)
    print("Event report:", report)

    events_df.to_csv(ALMATY_EVENTS_PATH, index=False)

    print("=== STEP 3. Build daily features ===")
    feature_df = build_feature_table(
        events_df=events_df,
        start_date=START_DATE,
        end_date=END_DATE,
        windows=ROLLING_WINDOWS,
    )
    feature_df.to_csv(DAILY_DATASET_PATH, index=False)

    feature_cols = build_feature_columns(feature_df)
    
    print("Feature count:", len(feature_cols))
    print("Feature columns:", feature_cols)
    
    print("=== STEP 3B. Save Orange exports ===")
    save_orange_exports(
        feature_df=feature_df,
        events_df=events_df,
        feature_cols=feature_cols,
    )

    print("=== STEP 4. Run experiments ===")
    all_results = []
    best_global = None

    for exp_name, exp_params in EXPERIMENTS.items():
        print(f"Running {exp_name} ...")
        exp_results, best_local = train_and_evaluate_experiment(
            exp_name=exp_name,
            exp_params=exp_params,
            feature_df=feature_df,
            events_df=events_df,
            feature_cols=feature_cols,
        )

        all_results.extend(exp_results)

        if best_global is None or best_local["metrics"]["f1"] > best_global["metrics"]["f1"]:
            best_global = best_local

    results_df = (
        pd.DataFrame(all_results)
        .sort_values(["f1", "recall", "precision"], ascending=False)
        .reset_index(drop=True)
    )
    results_df.to_csv(METRICS_PATH, index=False)

    print("=== STEP 5. Save best model ===")
    print("Best experiment:", best_global["experiment_name"])
    print("Best model:", best_global["model_name"])
    print("Best metrics:", best_global["metrics"])

    joblib.dump(best_global["model"], FINAL_MODEL_PATH)

    final_config = {
        "best_experiment_name": best_global["experiment_name"],
        "best_model_name": best_global["model_name"],
        "target_mag": best_global["params"]["target_mag"],
        "horizon_days": best_global["params"]["horizon_days"],
        "feature_cols": best_global["feature_cols"],
        "metrics": best_global["metrics"],
    }
    with open(FINAL_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(final_config, f, ensure_ascii=False, indent=4)

    importance_df = get_feature_importance(best_global["model"], best_global["feature_cols"])
    importance_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    # Honest note:
    # this is a simple demonstration forecast based on the last available feature state.
    # It is useful for diploma demonstration, but not a strict iterative future simulation.

    print("=== STEP 6. Build 3-month rolling forecast table ===")

    last_event_date = events_df["date"].max().normalize()

    forecast_start = last_event_date + pd.Timedelta(days=1)
    forecast_end = forecast_start + pd.DateOffset(months=3) - pd.Timedelta(days=1)

    forecast_df = make_forecast_table(
        model=best_global["model"],
        events_df=events_df,
        start_date=forecast_start,
        end_date=forecast_end,
        feature_cols=best_global["feature_cols"],
        experiment_name=best_global["experiment_name"],
        target_mag=best_global["params"]["target_mag"],
        horizon_days=best_global["params"]["horizon_days"],
    )

    forecast_df.to_csv(FORECAST_PATH, index=False)

    print("Forecast period:", forecast_start.date(), "to", forecast_end.date())
    print("Forecast saved:", FORECAST_PATH)
    print("Risk level counts:")
    print(forecast_df["risk_level"].value_counts())

    print("=== DONE ===")
    print("Saved:")
    print("-", ALMATY_EVENTS_PATH)
    print("-", DAILY_DATASET_PATH)
    print("-", METRICS_PATH)
    print("-", FINAL_MODEL_PATH)
    print("-", FINAL_CONFIG_PATH)
    print("-", FEATURE_IMPORTANCE_PATH)
    print("-", FORECAST_PATH)


if __name__ == "__main__":
    main()
