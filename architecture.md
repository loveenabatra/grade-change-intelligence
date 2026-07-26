# System Architecture

## Data flow in plain words

1. **Sources**: QCS history, MIS reports, DCS historian trends, operator actions, alarm
   history, scanner diagnostics and recipe limits feed the system (simulated realistically
   by `data_generator.py` since raw exports weren't provided with the brief).
2. **Feature layer**: raw signals are converted into model-ready features — current value,
   rate of change, rolling mean/std — per variable, per minute since the grade change began.
3. **Intelligence layer**:
   - The **risk classifier** flags when Basis Weight is heading off-spec.
   - The **deviation regressor** estimates how big that deviation will get, and is reused
     by the **recommender** to score candidate setpoint changes.
   - The **correlation engine** continuously compares live correlations against the four
     documented control loops to surface new/hidden relationships.
   - **Explainability** turns model internals into a plain-English rationale.
4. **Dashboard**: four Streamlit tabs surface all of the above to the operator.
5. **Feedback loop**: every accept/reject is stored in SQLite, closing the loop so
   suggestion quality can be measured — and, in a future iteration, used to retrain the
   models on real operator-validated outcomes.
