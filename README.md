# Grade Change Intelligence in Paper Making Process

An AI decision-support layer for Honeywell QCS Machine-Direction (MD) Control that:

1. **Predicts** whether Basis Weight will go off-spec (deviate >2.5% from setpoint) during a grade change, *before* it happens.
2. **Recommends** setpoint adjustments (stock flow, filler flow, steam pressure, machine speed) to stay within limits and reduce stabilization time.
3. **Explains** every prediction and recommendation (which signals drove it, and where it came from — historical data, recipe, or actuator constraints).
4. **Discovers hidden correlations** in process data that aren't part of the documented control loops.
5. **Learns from operators** — every accept/reject is logged for future accuracy evaluation.

Built with Python, scikit-learn, and Streamlit. No cloud services or GPU needed — runs entirely on your laptop.

---

## 1. Project structure

```
paper-grade-intelligence/
├── app.py                        # Streamlit dashboard (entry point)
├── requirements.txt
├── data/
│   ├── data_generator.py         # Generates synthetic-but-realistic process history
│   └── process_history.csv       # Generated dataset (created on first run)
├── models/
│   ├── train_model.py            # Trains risk classifier + deviation regressor
│   ├── predictor.py               # Loads models, predicts + explains
│   ├── risk_classifier.joblib     # Trained model (created on first run)
│   ├── deviation_regressor.joblib
│   └── feature_columns.joblib
├── analysis/
│   └── correlation_engine.py     # Known vs. new/hidden correlation discovery
├── recommendation/
│   └── recommender.py            # Setpoint search & recommendation with source tags
├── feedback/
│   ├── feedback_store.py         # SQLite-backed accept/reject logging
│   └── feedback.db               # Created automatically when you give feedback
└── utils/
    └── features.py               # Shared feature engineering (train + live predict)
```

### Why synthetic data?
The hackathon brief describes QCS/MIS/DCS historian data but doesn't supply an actual file.
`data_generator.py` simulates a paper machine run through 60 grade-change events with
realistic first-order-lag dynamics, and — importantly — injects a **hidden disturbance**
(furnish consistency) that affects Ash and Caliper but is *not* one of the four documented
control loops. This gives the correlation engine something genuine to discover, exactly as
the brief asks ("find new correlations not defined in the system"). If you get access to
real QCS/historian exports later, just replace `data/process_history.csv` with the same
column structure and everything downstream keeps working.

---

## 2. Setup on your MacBook Air (M2)

### Step 1 — Install Python (if you don't already have 3.10+)
```bash
python3 --version
```
If it's below 3.10, install via [python.org](https://www.python.org/downloads/macos/) or Homebrew:
```bash
brew install python
```

### Step 2 — Open the project folder in VS Code
Unzip the project you downloaded, then in VS Code:
`File → Open Folder…` → select `paper-grade-intelligence`.

Open a terminal inside VS Code: `Terminal → New Terminal`.

### Step 3 — Create and activate a virtual environment
```bash
cd paper-grade-intelligence
python3 -m venv venv
source venv/bin/activate
```
Your terminal prompt should now show `(venv)`.

### Step 4 — Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5 — Generate the synthetic dataset
```bash
python -m data.data_generator
```
You should see: `Wrote 2700 rows across 60 grade-change events to data/process_history.csv`

### Step 6 — Train the models
```bash
python -m models.train_model
```
You should see a metrics summary, e.g. `"risk_classifier_auc": 0.93`.

### Step 7 — Launch the dashboard
```bash
streamlit run app.py
```
This opens `http://localhost:8501` in your browser automatically.

> Tip: steps 5 and 6 also have buttons in the dashboard's sidebar if you skip them —
> the app will offer to generate data / train models for you on first launch.

---

## 3. Using the dashboard

- **Sidebar**: pick a grade-change event and scrub through the minutes since the change began.
- **Overview tab**: live risk %, predicted deviation, Basis Weight trend vs. recipe limits, and a plain-English rationale.
- **Correlation Explorer tab**: heatmap + a ranked table of correlations, labelled `known` (matches a documented loop) or `new / hidden`.
- **Recommendations tab**: top 3 setpoint adjustments with predicted impact and source tags; Accept/Reject buttons log your decision.
- **Feedback & Accuracy tab**: full log of past decisions and the running acceptance rate.

---

## 4. Pushing this project to your GitHub profile

If you don't have Git configured yet:
```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

Then, from inside the `paper-grade-intelligence` folder:

```bash
git init
git add .
git commit -m "Initial commit: Grade Change Intelligence system"
```

Create a new **empty** repository on GitHub (no README/gitignore, so it doesn't conflict):
1. Go to https://github.com/new
2. Name it e.g. `grade-change-intelligence`
3. Leave it empty, click **Create repository**
4. Copy the repository URL it shows you (looks like `https://github.com/<you>/grade-change-intelligence.git`)

Back in your terminal:
```bash
git branch -M main
git remote add origin https://github.com/<you>/grade-change-intelligence.git
git push -u origin main
```

If GitHub asks for a password, use a **Personal Access Token** instead (GitHub → Settings →
Developer settings → Personal access tokens → generate one with `repo` scope), or authenticate
once via `gh auth login` if you install the [GitHub CLI](https://cli.github.com/) (`brew install gh`).

---

## 5. How this maps to the hackathon deliverables

| Brief requirement | Where it's implemented |
|---|---|
| Predict off-spec risk before it happens | `models/train_model.py` (classifier), `models/predictor.py` |
| Recommend setpoints within safe limits | `recommendation/recommender.py` |
| Reduce stabilization time | Regressor scores candidate setpoints by predicted future deviation; lower = faster settle |
| Rationale behind prediction/recommendation | `predictor.py` (`rationale` field), shown in Overview tab |
| Use historical data + recipe + find new correlations | `analysis/correlation_engine.py` |
| Dashboard: correlations, impact, future trend, setpoints | `app.py` — Overview & Correlation Explorer tabs |
| Tag suggestions with source of inference | `source_tags` on every recommendation (`recommendation/recommender.py`) |
| Accept/reject + record responses | `feedback/feedback_store.py`, Recommendations & Feedback tabs |

---

## 6. Architecture

See `architecture.md` for a Mermaid diagram of the system, plus a ready-to-paste
prompt for napkin.ai if you'd prefer a more illustrative version.

## 7. Presentation

A slide outline mapped to the required template is in `presentation_notes.md` —
fill in the linked PowerPoint template with these talking points.
