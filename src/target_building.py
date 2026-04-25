import pandas as pd


def build_binary_target(df: pd.DataFrame, events_df: pd.DataFrame, target_mag: float, horizon_days: int) -> pd.DataFrame:
    """
    For each date:
    target = 1 if at least one earthquake with magnitude >= target_mag
    occurs in the next horizon_days days.
    """
    df = df.copy()
    events_df = events_df.copy()

    filtered_events = events_df.loc[events_df["magnitude"] >= target_mag, ["date"]].copy()
    future_event_dates = set(pd.to_datetime(filtered_events["date"]).dt.floor("D"))

    targets = []
    for current_date in pd.to_datetime(df["date"]):
        next_days = pd.date_range(
            start=current_date + pd.Timedelta(days=1),
            end=current_date + pd.Timedelta(days=horizon_days),
            freq="D",
        )
        has_event = int(any(day in future_event_dates for day in next_days))
        targets.append(has_event)

    df["target"] = targets
    return df
