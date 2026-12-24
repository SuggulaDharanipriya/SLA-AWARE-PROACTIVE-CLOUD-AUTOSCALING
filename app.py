"""
SLA-Aware Proactive Cloud Autoscaler -- dashboard entry point.

Run from the project root:
    streamlit run app.py

This file only handles page layout / navigation. All backend integration
lives in frontend/data_access.py; nothing in this package modifies or
duplicates the logic in src/.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

from frontend import data_access, styles
from frontend import (
    pages_overview,
    pages_forecast,
    pages_scaling,
    pages_sla,
    pages_anomaly,
    pages_comparison,
    pages_policies,
    pages_architecture,
    pages_about,
)

st.set_page_config(
    page_title="SLA-Aware Proactive Cloud Autoscaler",
    page_icon="\u2601\ufe0f",
    layout="wide",
    initial_sidebar_state="expanded",
)

styles.inject(st)


# ---------------------------------------------------------------------------
# Cached data loading -- cache key is the file's own mtime, so results are
# reloaded automatically whenever run_simulation.py / train.py rewrite them
# (whether that happens via the sidebar buttons or by hand in a terminal).
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _cached_results(version: float):
    return data_access.load_results(version)


@st.cache_data(show_spinner=False)
def _cached_timeseries(version: float):
    return data_access.load_timeseries(version)


@st.cache_resource(show_spinner=False)
def _cached_backend_status():
    return data_access.backend_import_status()


@st.cache_data(show_spinner=False)
def _cached_live_inference(_version_marker: float):
    return data_access.run_live_inference()


def load_all():
    results_v = data_access.file_version(data_access.RESULTS_JSON_PATH)
    ts_v = data_access.file_version(data_access.TIMESERIES_CSV_PATH)
    model_v = data_access.file_version(
        os.path.join(data_access.MODELS_DIR, "forecaster.joblib")
    )
    results = _cached_results(results_v)
    timeseries = _cached_timeseries(ts_v)
    live = _cached_live_inference(model_v + ts_v)
    return results, timeseries, live


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### SLA Autoscaler")
    st.caption("AI-Based Workload Prediction and SLA-Aware Resource Scaling")

    backend_status = _cached_backend_status()
    if backend_status["ml_importable"]:
        st.markdown(styles.status_pill("Backend connected", "ok"), unsafe_allow_html=True)
    elif backend_status["config_importable"]:
        st.markdown(styles.status_pill("Reports only (no live model)", "warn"), unsafe_allow_html=True)
    else:
        st.markdown(styles.status_pill("Backend not found", "bad"), unsafe_allow_html=True)

    st.write("")
    section = st.radio(
        "Section",
        [
            "Overview",
            "Workload Forecast",
            "Scaling Decision",
            "SLA Monitoring",
            "Anomaly Detection",
            "Reactive vs Proactive",
            "Policy Comparison & Ablations",
            "System Architecture",
            "Project Information",
        ],
        label_visibility="collapsed",
    )

    st.write("")
    st.markdown("##### Chart controls")
    window_minutes = st.select_slider(
        "Time window",
        options=[180, 360, 720, 1440, 2880, 4320],
        value=1440,
        format_func=lambda m: f"{m} min (~{m/1440:.1f} d)",
    )
    policy_view = st.radio("Policy", ["Both", "Reactive", "Proactive"], horizontal=True)

    st.write("")
    st.markdown("##### Controls")
    if st.button("Refresh results", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    if st.button("Run Simulation", use_container_width=True, type="primary"):
        with st.spinner("Running python run_simulation.py using the existing trained models..."):
            result = data_access.run_simulation_script()
        if result.ok:
            st.success("Simulation finished. Reloading results...")
            st.cache_data.clear()
            st.rerun()
        else:
            st.error(f"run_simulation.py exited with code {result.returncode}")
            with st.expander("Output"):
                st.code(result.stdout or "(no stdout)", language="text")
                st.code(result.stderr or "(no stderr)", language="text")

    with st.expander("Advanced: retrain models"):
        st.caption(
            "Runs `python train.py`. This OVERWRITES the saved model files "
            "in outputs/models/. Only do this if you understand that the "
            "current results were produced by the models currently saved "
            "there."
        )
        confirm = st.checkbox("I understand this overwrites the saved models")
        if st.button("Retrain now", disabled=not confirm, use_container_width=True):
            with st.spinner("Running python train.py (this can take a minute)..."):
                result = data_access.retrain_script()
            if result.ok:
                st.success("Training finished. Reloading...")
                st.cache_data.clear()
                st.rerun()
            else:
                st.error(f"train.py exited with code {result.returncode}")
                with st.expander("Output"):
                    st.code(result.stdout or "(no stdout)", language="text")
                    st.code(result.stderr or "(no stderr)", language="text")

    st.write("")
    st.caption("Data source: outputs/reports/*.json,csv (see System Architecture)")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="dash-header">
        <h1>SLA-Aware Proactive Cloud Autoscaler</h1>
        <p>AI-Based Workload Prediction and SLA-Aware Resource Scaling</p>
    </div>
    """,
    unsafe_allow_html=True,
)

results, timeseries, live = load_all()
policy_report = data_access.load_policy_comparison(
    data_access.file_version(data_access.POLICY_JSON_PATH))

if results is not None and results.get("schema") != "phase2":
    st.warning(
        "The saved results were produced by the Phase 1 code (before the "
        "pending-capacity and split-gap fixes). Run `python train.py` then "
        "`python run_simulation.py` to regenerate them with the current code."
    )

if section == "Overview":
    pages_overview.render(results, timeseries, live)
elif section == "Workload Forecast":
    pages_forecast.render(results, timeseries, live, window_minutes)
elif section == "Scaling Decision":
    pages_scaling.render(results, timeseries, window_minutes, policy_view)
elif section == "SLA Monitoring":
    pages_sla.render(results, timeseries, live, window_minutes, policy_view)
elif section == "Anomaly Detection":
    pages_anomaly.render(results, timeseries, window_minutes)
elif section == "Reactive vs Proactive":
    pages_comparison.render(results)
elif section == "Policy Comparison & Ablations":
    pages_policies.render(policy_report)
elif section == "System Architecture":
    pages_architecture.render()
elif section == "Project Information":
    pages_about.render()
