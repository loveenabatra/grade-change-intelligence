"""
train_model.py
---------------
Trains two models on the historical process data:

1. risk_classifier      -> RandomForestClassifier
   Predicts P(basis weight will go off-spec, i.e. deviate > 2.5%, within the
   next 10 minutes) using ONLY information available right now.

2. deviation_regressor  -> RandomForestRegressor
   Predicts the actual future max deviation (%) -- used by the recommender to
   score candidate setpoint adjustments.

Run:
    python -m models.train_model
Produces:
    models/risk_classifier.joblib
    models/deviation_regressor.joblib
    models/feature_columns.joblib
    models/metrics.json
"""

import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

from utils.features import build_features, get_feature_columns

DATA_PATH = "data/process_history.csv"
MODEL_DIR = "models"


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python -m data.data_generator` first."
        )

    raw = pd.read_csv(DATA_PATH)
    feat = build_features(raw)
    feature_cols = get_feature_columns()

    # Split by event_id so a whole grade-change event is either in train or test
    # (prevents leakage from adjacent minutes of the same event)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(feat, groups=feat["event_id"]))
    train, test = feat.iloc[train_idx], feat.iloc[test_idx]

    X_train, X_test = train[feature_cols], test[feature_cols]

    # --- Classifier: will it go off-spec in the near future? ---
    y_train_clf, y_test_clf = train["future_off_spec"], test["future_off_spec"]
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    clf.fit(X_train, y_train_clf)
    clf_probs = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test_clf, clf_probs) if y_test_clf.nunique() > 1 else float("nan")

    # --- Regressor: how big will the deviation get? ---
    y_train_reg, y_test_reg = train["future_max_deviation_pct"], test["future_max_deviation_pct"]
    reg = RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        random_state=42, n_jobs=-1,
    )
    reg.fit(X_train, y_train_reg)
    reg_preds = reg.predict(X_test)
    mae = mean_absolute_error(y_test_reg, reg_preds)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, f"{MODEL_DIR}/risk_classifier.joblib")
    joblib.dump(reg, f"{MODEL_DIR}/deviation_regressor.joblib")
    joblib.dump(feature_cols, f"{MODEL_DIR}/feature_columns.joblib")

    metrics = {
        "risk_classifier_auc": None if auc != auc else round(float(auc), 4),  # NaN check
        "deviation_regressor_mae_pct_points": round(float(mae), 4),
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "n_events_train": int(train["event_id"].nunique()),
        "n_events_test": int(test["event_id"].nunique()),
    }
    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
