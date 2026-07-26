# System Architecture

## Mermaid diagram

Paste this into any Mermaid renderer (GitHub renders it automatically when you view this
file in a repo, or use https://mermaid.live to export a PNG).

```mermaid
flowchart TB
    subgraph SRC["Data Sources"]
        A1[QCS History]
        A2[MIS Reports]
        A3[DCS Historian Trends]
        A4[Operator Actions / Alarm History]
        A5[Scanner Diagnostics]
        A6[Recipe Limits]
    end

    subgraph ING["Data & Feature Layer"]
        B1[data_generator.py\nsynthetic process history]
        B2[features.py\nlag / rolling stats / recipe context]
    end

    subgraph AI["Intelligence Layer"]
        C1[Risk Classifier\nRandomForestClassifier\nP off-spec next 10 min]
        C2[Deviation Regressor\nRandomForestRegressor\nfuture max deviation %]
        C3[Correlation Engine\nknown vs new/hidden loops]
        C4[Recommender\nsetpoint search + source tagging]
        C5[Explainability\nSHAP / feature importance rationale]
    end

    subgraph UI["Streamlit Dashboard"]
        D1[Overview: risk, trend, rationale]
        D2[Correlation Explorer: heatmap + new correlations]
        D3[Recommendations: setpoints + accept/reject]
        D4[Feedback & Accuracy]
    end

    subgraph FB["Feedback Loop"]
        E1[(feedback.db\nSQLite)]
    end

    A1 --> B1
    A2 --> B1
    A3 --> B1
    A4 --> B1
    A5 --> B1
    A6 --> B1
    B1 --> B2
    B2 --> C1
    B2 --> C2
    B2 --> C3
    C1 --> C4
    C2 --> C4
    C6[Recipe / Actuator Constraints] --> C4
    C1 --> C5
    C5 --> D1
    C2 --> D1
    C3 --> D2
    C4 --> D3
    D3 -->|accept / reject| E1
    E1 --> D4
    E1 -.future retraining.-> C1
    E1 -.future retraining.-> C2
```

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

---

## Prompt for napkin.ai

If you'd rather generate a more illustrative version in napkin.ai, paste this prompt:

> Create a system architecture diagram with 5 horizontal layers, top to bottom:
> (1) "Data Sources" containing 6 boxes: QCS History, MIS Reports, DCS Historian Trends,
> Operator Actions & Alarm History, Scanner Diagnostics, Recipe & Actuator Limits.
> (2) "Feature Engineering" with one box: "Lag / rolling-window features per process variable".
> (3) "AI Intelligence Layer" containing 4 boxes side by side: "Risk Classifier (off-spec
> probability)", "Deviation Regressor (predicted future deviation)", "Correlation Engine
> (known vs new/hidden correlations)", "Setpoint Recommender (constrained search + source
> tagging)", plus a small "Explainability" box feeding out of the Risk Classifier.
> (4) "Streamlit Dashboard" with 4 boxes: Overview, Correlation Explorer, Recommendations,
> Feedback & Accuracy.
> (5) "Feedback Store (SQLite)" at the bottom, receiving accept/reject input from
> Recommendations, feeding Feedback & Accuracy, and looping back with a dashed arrow to
> the AI Intelligence Layer labeled "future retraining".
> Use arrows top-to-bottom between layers, and a dashed loop-back arrow from the Feedback
> Store back up to the AI layer. Use a clean, technical/industrial color palette (blues and
> grays).
