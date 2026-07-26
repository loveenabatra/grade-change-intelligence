# Presentation Notes

Use these points to fill the slide template linked in the assignment (Problem, Approach,
Architecture, Demo, Results, Impact — adjust headers to match the actual template).

1. **Problem**: Grade changes cause off-spec/broke even with MD Control; no learning
   layer today; operator expertise is scarce; site data is underused.

2. **Approach**: A model-agnostic intelligence layer sits alongside (not replacing) QCS
   MD Control. It predicts risk 10 minutes ahead, recommends setpoints, explains why, and
   surfaces correlations the mill isn't tracking today.

3. **Architecture**: Data → Features → (Risk Classifier + Deviation Regressor +
   Correlation Engine) → Recommender → Streamlit Dashboard → Feedback Store → future
   retraining loop. (See `architecture.md`.)

4. **Demo flow**: Select a grade change → scrub to the risky minute → show risk % and
   rationale → show correlation heatmap and the "new/hidden" table → show top-3
   recommendations with source tags → accept one → show it logged in Feedback tab.

5. **Results** (fill with your own numbers after running `train_model.py`):
   - Risk classifier AUC: see `models/metrics.json`
   - Deviation regressor MAE: see `models/metrics.json`
   - Number of new/hidden correlations discovered above threshold: see Correlation
     Explorer tab.

6. **Impact**: Faster stabilization, fewer off-spec minutes, explainable guidance for
   newer operators, and a growing feedback dataset for continuous improvement.

7. **Limitations & next steps**: Currently trained on simulated data reflecting the
   documented process relationships; next step is validating against real QCS/DCS
   historian exports and retraining periodically on accumulated operator feedback.
