import streamlit as st

FLOW = [
    ("Workload", "data/workload_trace.csv -- synthetic per-minute CPU / memory / request-rate trace"),
    ("Feature Engineering", "src/preprocessing.py -- lags, rolling stats, time-of-day encodings"),
    ("LightGBM Forecast", "src/forecasting_model.py -- WorkloadForecaster, 15-min-ahead CPU + request rate"),
    ("Anomaly Detection", "src/anomaly_detector.py -- Isolation Forest, unsupervised"),
    ("SLA Risk Estimation", "src/sla_engine.py -- expected_latency_ms() queueing approximation"),
    ("Reactive / Proactive Decision", "src/sla_engine.py -- ReactivePolicy, ProactivePolicy"),
    ("Resource Scaling", "src/simulator.py -- provisioning delay + cooldowns applied minute-by-minute"),
    ("Evaluation", "src/evaluate.py -- plots + outputs/reports/results.json"),
]


def render():
    st.subheader("System Architecture")
    st.caption("The end-to-end pipeline, in the order data actually flows through it.")

    html = ['<div class="flow-wrap">']
    for i, (title, sub) in enumerate(FLOW):
        html.append(f'<div class="flow-box">{title}<span class="flow-sub">{sub}</span></div>')
        if i < len(FLOW) - 1:
            html.append('<div class="flow-arrow">&#8595;</div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)

    st.write("")
    st.markdown("##### Frontend &harr; backend connection")
    st.markdown(
        """
This dashboard is a **separate Streamlit app** (`app.py` + `frontend/`) that
never re-implements backend logic. It connects to the existing backend in
two ways:

1. **Reads the backend's own output files** -- `outputs/reports/results.json`
   and `outputs/reports/simulation_timeseries.csv`, written by
   `run_simulation.py`. This is the primary interface: every metric, table
   and comparison chart on this dashboard comes from these files, unedited.
2. **Optionally imports and calls the trained models directly** --
   `src.forecasting_model.WorkloadForecaster.load()` and
   `src.anomaly_detector.AnomalyDetector.load()` -- to show a live,
   fresh prediction on the Overview / Forecast / SLA pages. If those
   imports fail (e.g. LightGBM isn't installed in the environment running
   Streamlit), the dashboard falls back to file-based data only and says
   so explicitly, rather than guessing.

The **Run Simulation** and **Retrain** controls in the sidebar call
`run_simulation.py` and `train.py` as subprocesses -- literally the same
commands you would type at a terminal -- so the buttons can never drift
from the documented CLI behaviour.
        """
    )
