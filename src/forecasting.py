import pandas as pd


def make_forecast_table(
    model,
    feature_df: pd.DataFrame,
    feature_cols: list[str],
    threshold: float,
    experiment_name: str,
    target_mag: float,
    horizon_days: int,
) -> pd.DataFrame:
    X = feature_df[feature_cols]
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    return pd.DataFrame(
        {
            "date": feature_df["date"],
            "pred_proba": proba,
            "pred_class": pred,
            "experiment_name": experiment_name,
            "target_mag": target_mag,
            "horizon_days": horizon_days,
            "threshold": threshold,
        }
    )
