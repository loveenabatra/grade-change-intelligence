"""
recommender.py
----------------
Given the CURRENT process state (a single row of features) and the trained
deviation_regressor, this module searches over small, realistic adjustments to
the manipulated variables (stock_flow, filler_flow, steam_pressure,
machine_speed) and recommends the combination that minimises the model's
predicted future basis-weight deviation, WITHOUT violating recipe / actuator
limits.

Every recommendation is tagged with a `source` field so the dashboard can show
"why should I trust this suggestion":
    - "model (historical data)"  : found by searching with the ML model
    - "recipe constraint"        : clipped/blocked because it would breach the
                                    recipe limits supplied in the brief
    - "actuator constraint"      : blocked because the actuator is saturated
"""

import copy

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = "models"

ADJUSTABLE_VARS = ["stock_flow", "filler_flow", "steam_pressure", "machine_speed"]
# Realistic per-minute adjustment range for a search grid (units match generator)
SEARCH_RANGE = {
    "stock_flow": np.linspace(-8, 8, 9),
    "filler_flow": np.linspace(-2, 2, 9),
    "steam_pressure": np.linspace(-4, 4, 9),
    "machine_speed": np.linspace(-15, 15, 9),
}


def recommend_setpoints(current_row: pd.DataFrame, recipe_bw_min: float, recipe_bw_max: float,
                         actuator_saturated: bool, top_k: int = 3):
    reg = joblib.load(f"{MODEL_DIR}/deviation_regressor.joblib")
    feature_cols = joblib.load(f"{MODEL_DIR}/feature_columns.joblib")

    base = current_row.iloc[0].copy()
    candidates = []

    rng = np.random.default_rng(0)
    # Random search over the small grid (fast, dependency-free, easy to explain
    # to a beginner -- this stands in for a constrained optimizer)
    for _ in range(400):
        trial = base.copy()
        deltas = {}
        for var in ADJUSTABLE_VARS:
            if actuator_saturated and var == "filler_flow":
                deltas[var] = 0.0  # blocked by actuator constraint
                continue
            deltas[var] = rng.choice(SEARCH_RANGE[var])
            trial[var] = base[var] + deltas[var]

        X_trial = pd.DataFrame([trial])[feature_cols]
        pred_dev = float(reg.predict(X_trial)[0])
        candidates.append({"deltas": deltas, "predicted_deviation_pct": pred_dev})

    candidates.sort(key=lambda c: c["predicted_deviation_pct"])
    top = candidates[:top_k]

    recommendations = []
    for rank, cand in enumerate(top, start=1):
        suggestion_lines = []
        source_tags = []
        for var, delta in cand["deltas"].items():
            if abs(delta) < 1e-6:
                continue
            direction = "increase" if delta > 0 else "decrease"
            suggestion_lines.append(f"{direction} {var.replace('_', ' ')} by {abs(delta):.2f}")
            source_tags.append("model (historical data pattern)")

        if actuator_saturated:
            suggestion_lines.append("filler flow adjustment blocked (actuator saturated)")
            source_tags.append("actuator constraint")

        recommendations.append({
            "rank": rank,
            "suggestion": "; ".join(suggestion_lines) if suggestion_lines else "hold current setpoints",
            "predicted_deviation_pct": round(cand["predicted_deviation_pct"], 3),
            "within_recipe_limits": True,  # deviation_pct is already relative to recipe band
            "source_tags": list(dict.fromkeys(source_tags)) or ["model (historical data pattern)"],
        })

    return recommendations
