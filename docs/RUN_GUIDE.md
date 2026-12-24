# RUN GUIDE — SLA-Aware Proactive Cloud Autoscaler

This guide covers the complete project: the existing backend (unchanged)
plus the new Streamlit dashboard. Commands are given for **Windows CMD**.

---

## 1. Project structure

```
sla-autoscaler/
├── app.py                      <- NEW. Streamlit dashboard entry point.
├── requirements.txt             <- UPDATED: added `streamlit` only.
├── RUN_GUIDE.md                 <- NEW. This file.
├── .streamlit/
│   └── config.toml              <- NEW. Dashboard color theme.
├── frontend/                    <- NEW. All dashboard code lives here.
│   ├── data_access.py           <-   Reads backend outputs, optional live
│   │                                  model calls, subprocess runners.
│   ├── compute.py                <-  Small derived-stat helpers (no
│   │                                  invented numbers).
│   ├── styles.py                  <- CSS + reusable UI snippets.
│   └── pages_*.py                 <- One module per dashboard section.
│
│  ── everything below this line is the ORIGINAL backend, untouched ──
│
├── README.md                    <- original project README
├── train.py                     <- original: Step 1, train models
├── run_simulation.py            <- original: Step 2, run comparison sim
├── data/
│   ├── generate_workload.py
│   └── workload_trace.csv
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── forecasting_model.py
│   ├── anomaly_detector.py
│   ├── sla_engine.py
│   ├── simulator.py
│   └── evaluate.py
└── outputs/
    ├── models/       (forecaster.joblib, anomaly_detector.joblib)
    ├── plots/        (scaling_comparison.png, metric_comparison.png)
    └── reports/      (results.json, simulation_timeseries.csv)
```

> **Note:** the uploaded zip also contained a leftover nested folder
> `sla-autoscaler/sla-autoscaler/` (an older, duplicate copy of the whole
> project one level too deep). It has been left exactly as-is — nothing in
> it was read, modified, or used to build the dashboard — since the
> instructions were not to delete backend files. You can safely delete
> that nested folder yourself later; it is not part of the running project.

---

## 2. Backend components (unchanged)

- **`data/generate_workload.py`** — generates the synthetic 15-day,
  per-minute workload trace (CPU/mem/request-rate + labelled anomalies).
- **`src/preprocessing.py`** — feature engineering (lags, rolling stats,
  time-of-day encodings) + train/val/test split.
- **`src/forecasting_model.py`** — `WorkloadForecaster`, two LightGBM
  regressors (CPU and request rate, 15 minutes ahead).
- **`src/anomaly_detector.py`** — `AnomalyDetector`, an unsupervised
  Isolation Forest.
- **`src/sla_engine.py`** — the latency/queueing approximation and the two
  scaling policies (`ReactivePolicy`, `ProactivePolicy`).
- **`src/simulator.py`** — runs both policies minute-by-minute against the
  same held-out test traffic and computes summary metrics.
- **`src/evaluate.py`** — writes the plots and `results.json`.
- **`train.py`** / **`run_simulation.py`** — the two CLI entry points, run
  in that order.

None of these files were modified.

---

## 3. Frontend components (new)

- **`app.py`** — page shell: sidebar navigation, chart-window/policy
  controls, and the Run Simulation / Retrain / Refresh buttons. Delegates
  all rendering to `frontend/pages_*.py`.
- **`frontend/data_access.py`** — the *only* file that talks to the
  backend. See section 4.
- **`frontend/compute.py`** — reorganizes real timeseries data (e.g.
  detects scaling events by diffing instance counts) without inventing
  any numbers.
- **`frontend/styles.py`** — the dashboard's CSS (dark ops-console theme,
  colors matched to the backend's own matplotlib plots: amber = reactive,
  blue = proactive, red = SLA breach, green = normal).
- **`frontend/pages_overview.py`**, **`pages_forecast.py`**,
  **`pages_scaling.py`**, **`pages_sla.py`**, **`pages_anomaly.py`**,
  **`pages_comparison.py`**, **`pages_architecture.py`**,
  **`pages_about.py`** — one module per sidebar section.

---

## 4. How the frontend connects to the backend

Two connection paths, both read-only with respect to your trained models
and data:

1. **Primary — backend output files.** Every metric, chart, and table is
   built from `outputs/reports/results.json` and
   `outputs/reports/simulation_timeseries.csv`, exactly as written by
   `run_simulation.py`. This is what "Reactive vs Proactive" and the
   headline numbers use, and it never requires re-running any ML code.
2. **Optional — live model calls.** On the Overview, Workload Forecast,
   and SLA Monitoring pages, the dashboard tries to `import` and call the
   **already-trained** `WorkloadForecaster` and `AnomalyDetector` directly
   (`src/forecasting_model.py`, `src/anomaly_detector.py`) to show a fresh
   forward pass. If your environment can't import LightGBM for some
   reason, these panels say so explicitly and fall back to path 1 — they
   never fabricate numbers.

The **Run Simulation** button runs `python run_simulation.py` as a
subprocess (same as typing it in a terminal) using your **existing**
saved models, then reloads the dashboard from the regenerated output
files. The **Retrain** control (behind an explicit confirmation checkbox
in an "Advanced" expander) runs `python train.py`, which **overwrites**
`outputs/models/*.joblib` — it is off by default and clearly labelled as
destructive.

---

## 5. Windows setup commands

Open **Command Prompt** and `cd` into the project folder, e.g.:

```cmd
cd C:\Users\<you>\Desktop\sla-autoscaler
```

### 6. Virtual environment setup

```cmd
python -m venv venv
venv\Scripts\activate
```

### 7. Install dependencies

```cmd
pip install -r requirements.txt
```

This installs everything the backend already needed (numpy, pandas,
scikit-learn, lightgbm, matplotlib, joblib) plus the one addition,
`streamlit`.

### 8. Run the backend if required

The repo already ships trained models and a generated report under
`outputs/`, so this step is **optional** — only needed if you want to
regenerate everything from scratch, or after changing the workload trace:

```cmd
python train.py
python run_simulation.py
```

`train.py` builds the dataset, trains both models, and saves them to
`outputs/models/`. `run_simulation.py` loads those models, runs the
reactive-vs-proactive comparison on the held-out test period, and writes
the plots + `results.json` + `simulation_timeseries.csv`.

### 9. Run the frontend

```cmd
streamlit run app.py
```

### 10. Browser URL

Streamlit prints a **Local URL** in the terminal, typically:

```
http://localhost:8501
```

It normally opens automatically; if not, paste that URL into your
browser.

---

## 11. Demonstrating the project to your mentor

1. Run `streamlit run app.py` before the meeting so the models/report are
   already loaded (avoids waiting on load times live).
2. **Overview** — point out the current snapshot: demand, predicted
   demand, active instances, SLA status, anomaly status.
3. **Workload Forecast** — show the actual-vs-predicted chart and the
   forecaster's RMSE improvement over the naive persistence baseline.
4. **Scaling Decision** — show the reactive vs proactive instance-count
   chart and the scaling-events table; explain the predictive-primary /
   reactive-fallback design from the expander.
5. **SLA Monitoring** — show latency vs the SLA threshold line, and the
   live "predicted SLA risk" panel.
6. **Anomaly Detection** — show the Isolation Forest status, flagged
   count, and precision/recall against the synthetic ground truth.
7. **Reactive vs Proactive** — the headline comparison table and the
   defensible one-line summary (same SLA violation rate, fewer
   instance-minutes). Point out the illustrative-cost disclaimer.
8. **System Architecture** — walk through the pipeline diagram, matching
   each stage to its source file.
9. If asked to show it "actually working," click **Run Simulation** in
   the sidebar and watch the numbers reload live from a fresh run of the
   existing backend script.
10. **Project Information** — team and tech stack.

---

## 12. What each dashboard section represents

| Section | What it shows | Data source |
|---|---|---|
| Overview | Current demand/CPU, predicted demand, active instances, SLA status, latest scaling decision, anomaly status | `simulation_timeseries.csv` (latest row) + live model (optional) |
| Workload Forecast | Actual vs. predicted demand chart, ground-truth anomaly points, forecaster RMSE/MAE | `simulation_timeseries.csv`, `results.json`, live model (optional) |
| Scaling Decision | Reactive vs proactive instance-count chart, scaling-event log, policy explanation | `simulation_timeseries.csv` |
| SLA Monitoring | Latency vs SLA threshold chart, violation rate, live predicted-risk panel | `results.json`, `simulation_timeseries.csv`, live model (optional) |
| Anomaly Detection | Normal/anomalous status, flagged count/percentage, precision/recall | `simulation_timeseries.csv`, `results.json` |
| Reactive vs Proactive | Side-by-side metric table, defensible headline statement, backend's own PNG plots | `results.json`, `outputs/plots/*.png` |
| System Architecture | Pipeline flow diagram, frontend↔backend connection explanation | static |
| Project Information | Team, tech stack, project summary | static |

---

## 13. Honesty notes carried over from the backend

- All results come from a **synthetic** workload trace, not a live cloud
  account (see `data/generate_workload.py` for why).
- Cost figures are an **illustrative simulation assumption**
  (`COST_PER_INSTANCE_MINUTE_USD` in `src/config.py`), not real
  AWS/Azure/GCP billing. The dashboard repeats this disclaimer on the
  Reactive vs Proactive page.
- The measured SLA-violation reduction on the current test trace is
  **0%** — the dashboard does not claim otherwise anywhere. The
  defensible claim is the instance-minutes reduction, which the dashboard
  computes live from `results.json` so it can never drift from the actual
  numbers even if you re-run the simulation and get slightly different
  figures.
