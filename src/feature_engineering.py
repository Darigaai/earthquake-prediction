import numpy as np
import pandas as pd


def build_daily_calendar(start_date: str, end_date: str) -> pd.DataFrame:
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    return pd.DataFrame({"date": dates})


def aggregate_events_by_day(events_df: pd.DataFrame) -> pd.DataFrame:
    df = events_df.copy()

    grouped = (
        df.groupby("date")
        .agg(
            n_events=("magnitude", "size"),
            mag_max=("magnitude", "max"),
            mag_sum=("magnitude", "sum"),
            depth_sum=("depth_km", "sum"),
            n_m4=("magnitude", lambda x: int((x >= 4.0).sum())),
            n_m5=("magnitude", lambda x: int((x >= 5.0).sum())),
        )
        .reset_index()
    )

    return grouped


def make_daily_base_dataset(events_df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    calendar_df = build_daily_calendar(start_date, end_date)
    daily_agg = aggregate_events_by_day(events_df)

    daily_df = calendar_df.merge(daily_agg, on="date", how="left")

    fill_zero_cols = ["n_events", "mag_max", "mag_sum", "depth_sum", "n_m4", "n_m5"]
    daily_df[fill_zero_cols] = daily_df[fill_zero_cols].fillna(0)

    return daily_df


def add_rolling_features(df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    df = df.copy().sort_values("date").reset_index(drop=True)

    for w in windows:
        df[f"n_events_{w}"] = df["n_events"].rolling(window=w, min_periods=1).sum()
        df[f"mag_max_{w}"] = df["mag_max"].rolling(window=w, min_periods=1).max()
        df[f"mag_sum_{w}"] = df["mag_sum"].rolling(window=w, min_periods=1).sum()
        df[f"depth_sum_{w}"] = df["depth_sum"].rolling(window=w, min_periods=1).sum()
        df[f"n_m4_{w}"] = df["n_m4"].rolling(window=w, min_periods=1).sum()
        df[f"n_m5_{w}"] = df["n_m5"].rolling(window=w, min_periods=1).sum()

        df[f"mag_mean_{w}"] = df[f"mag_sum_{w}"] / w
        df[f"depth_mean_{w}"] = df[f"depth_sum_{w}"] / w

    return df


def _days_since_condition(series: pd.Series) -> pd.Series:
    last_seen = None
    result = []

    for i, val in enumerate(series):
        if bool(val):
            last_seen = i
            result.append(0)
        else:
            if last_seen is None:
                result.append(np.nan)
            else:
                result.append(i - last_seen)

    return pd.Series(result, index=series.index)


def add_days_since_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["days_since_last_event"] = _days_since_condition(df["n_events"] > 0)
    df["days_since_last_m4"] = _days_since_condition(df["n_m4"] > 0)
    df["days_since_last_m5"] = _days_since_condition(df["n_m5"] > 0)

    for col in ["days_since_last_event", "days_since_last_m4", "days_since_last_m5"]:
        df[col] = df[col].fillna(9999)

    return df


def safe_ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    return pd.Series(np.where(b != 0, a / b, 0.0), index=a.index)


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "n_events_7" in df.columns and "n_events_30" in df.columns:
        df["ratio_events_7_30"] = safe_ratio(df["n_events_7"], df["n_events_30"])

    if "n_events_30" in df.columns and "n_events_90" in df.columns:
        df["ratio_events_30_90"] = safe_ratio(df["n_events_30"], df["n_events_90"])

    if "n_m4_7" in df.columns and "n_m4_30" in df.columns:
        df["ratio_m4_7_30"] = safe_ratio(df["n_m4_7"], df["n_m4_30"])

    if "n_m5_7" in df.columns and "n_m5_30" in df.columns:
        df["ratio_m5_7_30"] = safe_ratio(df["n_m5_7"], df["n_m5_30"])

    return df


def build_feature_table(events_df: pd.DataFrame, start_date: str, end_date: str, windows: list[int]) -> pd.DataFrame:
    daily_df = make_daily_base_dataset(events_df, start_date, end_date)
    daily_df = add_rolling_features(daily_df, windows)
    daily_df = add_days_since_features(daily_df)
    daily_df = add_ratio_features(daily_df)
    return daily_df
