"""
app.py
------
Streamlit dashboard for the "Grade Change Intelligence in Paper Making Process"
hackathon solution.

Run with:
    streamlit run app.py
"""

import os
import subprocess
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis.correlation_engine import correlation_matrix, discover_new_correlations
from feedback.feedback_store import get_all_feedback, log_feedback, acceptance_rate
from models.predictor import predict_risk
from recommendation.recommender import recommend_setpoints
from utils.features import build_features, get_feature_columns

DATA_PATH = "data/process_history.csv"

st.set_page_config(page_title="Grade Change Intelligence", layout="wide")


# ---------------------------------------------------------------------------
# Data / model bootstrap helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    raw = pd.read_csv(DATA_PATH)
    feat = build_features(raw)
    return raw, feat


def models_exist():
    return all(
        os.path.exists(f"models/{f}")
        for f in ("risk_classifier.joblib", "deviation_regressor.joblib", "feature_columns.joblib")
    )


st.sidebar.title("⚙️ Setup")

if not os.path.exists(DATA_PATH):
    st.sidebar.warning("No process data found yet.")
    if st.sidebar.button("Generate synthetic process history"):
        subprocess.run([sys.executable, "-m", "data.data_generator"], check=True)
        st.rerun()
    st.stop()

if not models_exist():
    st.sidebar.warning("Models not trained yet.")
    if st.sidebar.button("Train models now"):
        with st.spinner("Training risk classifier & deviation regressor..."):
            subprocess.run([sys.executable, "-m", "models.train_model"], check=True)
        st.rerun()
    st.stop()

raw, feat = load_data()
feature_cols = get_feature_columns()

st.sidebar.success(f"Data: {len(raw)} rows / {raw['event_id'].nunique()} grade-change events")
event_ids = sorted(raw["event_id"].unique())
selected_event = st.sidebar.selectbox("Select grade-change event", event_ids)

event_df = feat[feat["event_id"] == selected_event].reset_index(drop=True)
max_t = len(event_df) - 1
selected_minute = st.sidebar.slider("Minutes since grade change", 0, max_t, min(10, max_t))

current_row = event_df.iloc[[selected_minute]]
from_grade = current_row["from_grade"].values[0]
to_grade = current_row["to_grade"].values[0]
st.sidebar.markdown(f"**Transition:** `{from_grade}` → `{to_grade}`")

st.title("📄 Grade Change Intelligence — Paper Making Process")
st.caption(
    "AI decision-support layer on top of Honeywell QCS MD Control: predicts Basis Weight "
    "risk during grade changes, recommends setpoints, explains why, and learns from operator feedback."
)

tab_overview, tab_correlations, tab_recommend, tab_feedback = st.tabs(
    ["📈 Overview", "🔗 Correlation Explorer", "🎯 Recommendations", "📝 Feedback & Accuracy"]
)

# ---------------------------------------------------------------------------
# Tab 1: Overview
# ---------------------------------------------------------------------------
with tab_overview:
    col1, col2, col3 = st.columns(3)

    result = predict_risk(current_row)
    col1.metric("Risk of exceeding ±2.5% (next 10 min)", f"{result['risk_probability']*100:.1f}%")
    col2.metric("Predicted future max deviation", f"{result['predicted_future_deviation_pct']:.2f}%")
    col3.metric("Current deviation", f"{current_row['deviation_pct'].values[0]:.2f}%")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=event_df["time_since_grade_change"], y=event_df["basis_weight"],
                              name="Basis Weight", line=dict(color="royalblue")))
    fig.add_trace(go.Scatter(x=event_df["time_since_grade_change"], y=event_df["basis_weight_setpoint"],
                              name="Setpoint", line=dict(color="gray", dash="dash")))
    fig.add_trace(go.Scatter(x=event_df["time_since_grade_change"], y=event_df["recipe_bw_min"],
                              name="Recipe min", line=dict(color="firebrick", dash="dot")))
    fig.add_trace(go.Scatter(x=event_df["time_since_grade_change"], y=event_df["recipe_bw_max"],
                              name="Recipe max", line=dict(color="firebrick", dash="dot")))
    fig.add_vline(x=selected_minute, line_color="green", line_dash="dash")
    fig.update_layout(title="Basis Weight trajectory vs recipe limits", xaxis_title="Minutes since grade change",
                       yaxis_title="Basis Weight (gsm)", height=420)
    st.plotly_chart(fig, use_container_width=True)

    st.info(result["rationale"])

    with st.expander("Show raw process variables at this minute"):
        st.dataframe(current_row[["stock_flow", "filler_flow", "steam_pressure", "machine_speed",
                                   "moisture", "ash", "caliper", "furnish_consistency",
                                   "actuator_saturated", "disturbance_event"]])

# ---------------------------------------------------------------------------
# Tab 2: Correlation Explorer
# ---------------------------------------------------------------------------
with tab_correlations:
    st.subheader("Correlation heatmap (selected event)")
    cm = correlation_matrix(raw, event_id=selected_event)
    heat = go.Figure(data=go.Heatmap(z=cm.values, x=cm.columns, y=cm.columns,
                                      colorscale="RdBu", zmin=-1, zmax=1))
    heat.update_layout(height=500)
    st.plotly_chart(heat, use_container_width=True)

    st.subheader("New / hidden correlations discovered across all events")
    st.caption(
        "Pairs are flagged 'known' if they match a documented QCS control loop from the brief, "
        "otherwise 'new / hidden' -- these are candidate relationships the mill may not be tracking today."
    )
    threshold = st.slider("Minimum average |correlation| to flag", 0.3, 0.9, 0.55, 0.05)
    new_corr = discover_new_correlations(raw, threshold=threshold)
    st.dataframe(new_corr, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 3: Recommendations
# ---------------------------------------------------------------------------
with tab_recommend:
    st.subheader("Recommended setpoint adjustments")
    st.caption("Each suggestion is tagged with its source so operators know why to trust it.")

    recs = recommend_setpoints(
        current_row,
        recipe_bw_min=current_row["recipe_bw_min"].values[0],
        recipe_bw_max=current_row["recipe_bw_max"].values[0],
        actuator_saturated=bool(current_row["actuator_saturated"].values[0]),
    )

    for r in recs:
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            with c1:
                st.markdown(f"**#{r['rank']}** — {r['suggestion']}")
                st.caption(f"Predicted future deviation if applied: {r['predicted_deviation_pct']:.2f}%  |  "
                           f"Source: {', '.join(r['source_tags'])}")
            with c2:
                b1, b2 = st.columns(2)
                if b1.button("✅ Accept", key=f"accept_{r['rank']}"):
                    log_feedback(selected_event, selected_minute, r["suggestion"], r["source_tags"],
                                 r["predicted_deviation_pct"], "accept")
                    st.success("Recorded: accepted")
                if b2.button("❌ Reject", key=f"reject_{r['rank']}"):
                    log_feedback(selected_event, selected_minute, r["suggestion"], r["source_tags"],
                                 r["predicted_deviation_pct"], "reject")
                    st.warning("Recorded: rejected")

# ---------------------------------------------------------------------------
# Tab 4: Feedback & Accuracy
# ---------------------------------------------------------------------------
with tab_feedback:
    st.subheader("Operator feedback log")
    fb = get_all_feedback()
    if fb.empty:
        st.write("No feedback recorded yet. Accept or reject a suggestion in the Recommendations tab.")
    else:
        rate = acceptance_rate()
        st.metric("Suggestion acceptance rate", f"{rate*100:.1f}%")
        st.dataframe(fb, use_container_width=True)
