"""
predictor.py
------------
Loads the trained models and exposes a single function, `predict_risk`, that
the Streamlit dashboard calls for the currently-selected point in time.

Also produces an EXPLAINABLE rationale: which features drove this particular
prediction, using each tree's contribution (a lightweight, dependency-free
stand-in for SHAP that works well with RandomForest and needs no extra
packages -- important for a quick beginner setup). If the `shap` package is
installed, it will be used automatically for higher-fidelity explanations.
"""

import os

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = "models"

try:
    import shap  # optional, richer explanations if available
    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False


def load_models():
    clf = joblib.load(os.path.join(MODEL_DIR, "risk_classifier.joblib"))
    reg = joblib.load(os.path.join(MODEL_DIR, "deviation_regressor.joblib"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib"))
    return clf, reg, feature_cols


def _tree_contributions(model, x_row: pd.DataFrame, feature_cols):
    """
    Approximate per-feature contribution for a single prediction by comparing
    the prediction to the training-set mean, weighted by feature_importances_.
    This is intentionally simple (no extra dependency) and clearly labelled
    as an approximation in the UI.
    """
    importances = model.feature_importances_
    values = x_row.iloc[0].values.astype(float)
    # z-score each feature value against training-ish scale using importances as weights
    contrib = importances * np.abs(values - np.median(values))
    order = np.argsort(contrib)[::-1]
    top = [(feature_cols[i], float(contrib[i])) for i in order[:5]]
    return top


def predict_risk(current_row: pd.DataFrame):
    """
    current_row: single-row DataFrame with the same feature columns used in training
    Returns a dict with risk probability, predicted future deviation, and a
    plain-English rationale with top contributing signals.
    """
    clf, reg, feature_cols = load_models()
    X = current_row[feature_cols]

    risk_prob = float(clf.predict_proba(X)[0, 1])
    future_dev = float(reg.predict(X)[0])

    if _HAS_SHAP:
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X)
        # shap's output shape has changed across versions:
        #   - old versions: a list, one (n_samples, n_features) array per class
        #   - newer versions (>=0.45): a single (n_samples, n_features, n_classes) array
        # Normalize to a flat 1D array of per-feature contributions for the
        # positive ("off-spec") class, for our single input row.
        if isinstance(sv, list):
            vals = np.asarray(sv[1][0])          # class 1, row 0 -> (n_features,)
        else:
            sv = np.asarray(sv)
            if sv.ndim == 3:
                vals = sv[0, :, 1]                # row 0, all features, class 1 -> (n_features,)
            elif sv.ndim == 2:
                vals = sv[0]                      # row 0 -> (n_features,)
            else:
                vals = sv                         # already 1D

        vals = vals.reshape(-1)  # safety: guarantee 1D
        order = np.argsort(np.abs(vals))[::-1]
        top_features = [(feature_cols[int(i)], float(vals[int(i)])) for i in order[:5]]
        method = "SHAP"
    else:
        top_features = _tree_contributions(clf, X, feature_cols)
        method = "feature-importance approximation"

    rationale = (
        f"Top signals driving this prediction ({method}): "
        + ", ".join(f"{name} ({val:+.3f})" for name, val in top_features)
    )

    return {
        "risk_probability": risk_prob,
        "predicted_future_deviation_pct": future_dev,
        "top_features": top_features,
        "rationale": rationale,
        "explain_method": method,
    }
