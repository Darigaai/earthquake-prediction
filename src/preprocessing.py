import pandas as pd


def clean_events(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    required_cols = ["datetime_utc", "latitude", "longitude", "magnitude"]
    df = df.dropna(subset=required_cols)

    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["magnitude"] = pd.to_numeric(df["magnitude"], errors="coerce")
    df["depth_km"] = pd.to_numeric(df["depth_km"], errors="coerce")

    df = df.dropna(subset=["datetime_utc", "latitude", "longitude", "magnitude"])

    # Simple physical sanity filters
    df = df[(df["latitude"] >= -90) & (df["latitude"] <= 90)]
    df = df[(df["longitude"] >= -180) & (df["longitude"] <= 180)]
    df = df[df["magnitude"] > 0]

    df = df.sort_values("datetime_utc").reset_index(drop=True)
    return df


def filter_by_region(
    df: pd.DataFrame,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> pd.DataFrame:
    df = df.copy()

    mask = (
        (df["latitude"] >= lat_min)
        & (df["latitude"] <= lat_max)
        & (df["longitude"] >= lon_min)
        & (df["longitude"] <= lon_max)
    )

    return df.loc[mask].copy()


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    subset_cols = ["datetime_utc", "latitude", "longitude", "magnitude", "depth_km"]
    if "event_id" in df.columns and df["event_id"].notna().any():
        subset_cols = ["event_id"]

    df = df.drop_duplicates(subset=subset_cols)
    df = df.sort_values("datetime_utc").reset_index(drop=True)
    return df


def add_date_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["datetime_utc"]).dt.floor("D").dt.tz_localize(None)
    return df


def basic_event_report(df: pd.DataFrame) -> dict:
    return {
        "n_rows": int(len(df)),
        "date_min": str(df["datetime_utc"].min()) if len(df) else None,
        "date_max": str(df["datetime_utc"].max()) if len(df) else None,
        "mag_min": float(df["magnitude"].min()) if len(df) else None,
        "mag_max": float(df["magnitude"].max()) if len(df) else None,
        "n_ge_4_0": int((df["magnitude"] >= 4.0).sum()) if len(df) else 0,
        "n_ge_5_0": int((df["magnitude"] >= 5.0).sum()) if len(df) else 0,
    }
