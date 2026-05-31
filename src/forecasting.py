import pandas as pd


def get_col(df: pd.DataFrame, possible_names: list[str]) -> str:
    for name in possible_names:
        if name in df.columns:
            return name

    raise KeyError(
        f"None of these columns found: {possible_names}. "
        f"Existing columns: {list(df.columns)}"
    )


def risk_level(p: float) -> str:
    if p >= 0.12:
        return "HIGH"
    elif p >= 0.07:
        return "MEDIUM"
    else:
        return "LOW"


def build_features_for_date(
    events_df: pd.DataFrame,
    current_date,
    feature_cols: list[str],
) -> pd.DataFrame:
    current_date = pd.to_datetime(current_date)

    past_events = events_df[events_df["date"] < current_date].copy()

    mag_col = get_col(past_events, ["MagSize", "magnitude", "mag"])
    depth_col = get_col(past_events, ["Depth", "depth", "depth_km"])

    features = {}

    features["n_events"] = 0
    features["mag_max"] = 0
    features["mag_sum"] = 0
    features["depth_sum"] = 0
    features["n_m4"] = 0
    features["n_m5"] = 0

    windows = [1, 7, 30, 90]

    for w in windows:
        start_date = current_date - pd.Timedelta(days=w)
        window_events = past_events[past_events["date"] >= start_date]

        features[f"n_events_{w}"] = len(window_events)

        if len(window_events) == 0:
            features[f"mag_max_{w}"] = 0
            features[f"mag_sum_{w}"] = 0
            features[f"depth_sum_{w}"] = 0
            features[f"n_m4_{w}"] = 0
            features[f"n_m5_{w}"] = 0
            features[f"mag_mean_{w}"] = 0
            features[f"depth_mean_{w}"] = 0
        else:
            features[f"mag_max_{w}"] = window_events[mag_col].max()
            features[f"mag_sum_{w}"] = window_events[mag_col].sum()
            features[f"depth_sum_{w}"] = window_events[depth_col].sum()
            features[f"n_m4_{w}"] = (window_events[mag_col] >= 4.0).sum()
            features[f"n_m5_{w}"] = (window_events[mag_col] >= 5.0).sum()
            features[f"mag_mean_{w}"] = window_events[mag_col].mean()
            features[f"depth_mean_{w}"] = window_events[depth_col].mean()

    if len(past_events) == 0:
        features["days_since_last_event"] = 9999
    else:
        last_event_date = past_events["date"].max()
        features["days_since_last_event"] = (current_date - last_event_date).days

    m4_events = past_events[past_events[mag_col] >= 4.0]

    if len(m4_events) == 0:
        features["days_since_last_m4"] = 9999
    else:
        last_m4_date = m4_events["date"].max()
        features["days_since_last_m4"] = (current_date - last_m4_date).days

    m5_events = past_events[past_events[mag_col] >= 5.0]

    if len(m5_events) == 0:
        features["days_since_last_m5"] = 9999
    else:
        last_m5_date = m5_events["date"].max()
        features["days_since_last_m5"] = (current_date - last_m5_date).days

    def safe_ratio(a, b):
        return a / b if b != 0 else 0

    features["ratio_events_7_30"] = safe_ratio(
        features.get("n_events_7", 0),
        features.get("n_events_30", 0),
    )

    features["ratio_events_30_90"] = safe_ratio(
        features.get("n_events_30", 0),
        features.get("n_events_90", 0),
    )

    features["ratio_m4_7_30"] = safe_ratio(
        features.get("n_m4_7", 0),
        features.get("n_m4_30", 0),
    )

    features["ratio_m5_7_30"] = safe_ratio(
        features.get("n_m5_7", 0),
        features.get("n_m5_30", 0),
    )

    row = pd.DataFrame([features])

    for col in feature_cols:
        if col not in row.columns:
            row[col] = 0

    row = row[feature_cols]

    return row


def make_forecast_table(
    model,
    events_df: pd.DataFrame,
    start_date,
    end_date,
    feature_cols: list[str],
    experiment_name: str,
    target_mag: float,
    horizon_days: int,
) -> pd.DataFrame:
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    results = []

    future_dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="D",
    )

    for current_date in future_dates:
        X = build_features_for_date(
            events_df=events_df,
            current_date=current_date,
            feature_cols=feature_cols,
        )

        proba = model.predict_proba(X)[0, 1]

        results.append(
            {
                "date": current_date.date(),
                "pred_proba": proba,
                "risk_percent": round(proba * 100, 2),
                "risk_level": risk_level(proba),
                "confidence": round(abs(proba - 0.5), 4),
                "experiment_name": experiment_name,
                "target_mag": target_mag,
                "horizon_days": horizon_days,
            }
        )

    return pd.DataFrame(results)