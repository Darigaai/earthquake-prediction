import pandas as pd


def load_merged_earthquake_data(path: str) -> pd.DataFrame:
    """
    Loads the ready merged earthquake CSV and standardizes columns
    for the rest of the project.

    Expected real columns from the user's file:
    Id, Year, Month, Day, Hour, Minute, Second,
    Latitude, Longitude, Depth, MagSize, MagType,
    datetime_utc, date
    """
    df = pd.read_csv(path)

    required_cols = ["Latitude", "Longitude", "MagSize"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in merged CSV: {missing}")

    out = pd.DataFrame()

    if "datetime_utc" in df.columns:
        out["datetime_utc"] = pd.to_datetime(df["datetime_utc"], errors="coerce", utc=True)
    else:
        # Build datetime from parts if needed
        out["datetime_utc"] = pd.to_datetime(
            dict(
                year=pd.to_numeric(df["Year"], errors="coerce"),
                month=pd.to_numeric(df["Month"], errors="coerce"),
                day=pd.to_numeric(df["Day"], errors="coerce"),
                hour=pd.to_numeric(df.get("Hour", 0), errors="coerce").fillna(0),
                minute=pd.to_numeric(df.get("Minute", 0), errors="coerce").fillna(0),
                second=pd.to_numeric(df.get("Second", 0), errors="coerce").fillna(0),
            ),
            errors="coerce",
            utc=True,
        )

    out["latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
    out["magnitude"] = pd.to_numeric(df["MagSize"], errors="coerce")
    out["depth_km"] = pd.to_numeric(df["Depth"], errors="coerce") if "Depth" in df.columns else None
    out["source"] = "merged_csv"

    # Optional original id
    out["event_id"] = df["Id"].astype(str) if "Id" in df.columns else None

    return out[["event_id", "datetime_utc", "latitude", "longitude", "magnitude", "depth_km", "source"]]
