"""
features.py
------------
Shared feature engineering so training and live prediction use identical logic.

For every timestamp we build a feature row from a short trailing window of the
process history (this mimics what would be available in real-time from the
QCS/DCS historian): current values, short-term rate-of-change, and rolling
volatility of the manipulated & quality variables.
"""

import numpy as np
import pandas as pd

BASE_VARS = [
    "basis_weight", "stock_flow", "filler_flow", "steam_pressure",
    "machine_speed", "moisture", "ash", "caliper", "furnish_consistency",
]

FEATURE_COLUMNS = None  # set after build_features is called once


def build_features(df: pd.DataFrame, window: int = 5, horizon: int = 10) -> pd.DataFrame:
    """
    Build a supervised-learning table.

    Inputs (X): current + lagged/rolling stats of process variables, plus
                time_since_grade_change and actuator_saturated flag.
    Targets (y):
        future_max_deviation_pct : the worst basis-weight deviation (%) that will
                                    occur in the NEXT `horizon` minutes
        future_off_spec          : 1 if that future max deviation exceeds 2.5%

    This lets the model predict risk BEFORE the limit is actually breached,
    which is the whole point of "grade change intelligence".
    """
    df = df.sort_values(["event_id", "t"]).reset_index(drop=True)
    out = df.copy()

    for var in BASE_VARS:
        grp = out.groupby("event_id")[var]
        out[f"{var}_roc"] = grp.diff().fillna(0.0)                     # rate of change
        out[f"{var}_rollmean"] = grp.transform(lambda s: s.rolling(window, min_periods=1).mean())
        out[f"{var}_rollstd"] = grp.transform(lambda s: s.rolling(window, min_periods=1).std().fillna(0.0))

    # Future targets: look ahead `horizon` rows WITHIN the same event
    def future_max_dev(group):
        dev = group["deviation_pct"].values
        n = len(dev)
        fmax = np.zeros(n)
        for i in range(n):
            end = min(i + 1 + horizon, n)
            fmax[i] = dev[i + 1:end].max() if i + 1 < end else dev[i]
        return pd.Series(fmax, index=group.index)

    out["future_max_deviation_pct"] = out.groupby("event_id", group_keys=False).apply(future_max_dev)
    out["future_off_spec"] = (out["future_max_deviation_pct"] > 2.5).astype(int)

    global FEATURE_COLUMNS
    feature_cols = ["time_since_grade_change", "actuator_saturated", "disturbance_event"]
    for var in BASE_VARS:
        feature_cols += [var, f"{var}_roc", f"{var}_rollmean", f"{var}_rollstd"]
    FEATURE_COLUMNS = feature_cols

    return out


def get_feature_columns():
    return FEATURE_COLUMNS
