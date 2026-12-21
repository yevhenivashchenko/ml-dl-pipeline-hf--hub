from typing import Any, Dict, List
import numpy as np
import pandas as pd


def run_quality_report(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    reference_df: pd.DataFrame | None = None,
    drift_z_threshold: float = 2.5,
) -> Dict[str, Any]:
    missing_ratio = {col: float(df[col].isna().mean()) for col in df.columns if col in df}
    dtypes_map = {col: str(df[col].dtype) for col in df.columns}
    drift_alerts: Dict[str, float] = {}

    if reference_df is not None:
        for col in numeric_cols:
            if col in df.columns and col in reference_df.columns:
                ref_mean = float(reference_df[col].mean())
                ref_std = float(reference_df[col].std()) or 1.0
                cur_mean = float(df[col].mean())
                z_shift = abs(cur_mean - ref_mean) / ref_std
                drift_alerts[col] = round(z_shift, 4)

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "missing_ratio": missing_ratio,
        "dtypes": dtypes_map,
        "drift_z_scores": drift_alerts,
        "high_drift_features": [k for k, v in drift_alerts.items() if v > drift_z_threshold],
        "iqr_bounds": {
            col: {
                "q25": float(np.nanpercentile(df[col].to_numpy(dtype=float), 25)),
                "q75": float(np.nanpercentile(df[col].to_numpy(dtype=float), 75)),
            }
            for col in numeric_cols
            if col in df.columns
        },
    }
