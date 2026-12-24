import streamlit as st

from frontend import compute
from frontend.styles import metric_card, status_pill


def render(results, timeseries, live):
    st.subheader("Overview")
    st.caption(
        "A live snapshot of the held-out test-period simulation: the last "
        "simulated minute, forecast context where available, and the "
        "headline comparison between policies."
    )

    if timeseries is None or results is None:
        st.warning(
            "No simulation outputs found yet. Run `python run_simulation.py` "
            "from the project root, or use the **Run Simulation** button in "
            "the sidebar, then reopen this page."
        )
        return

    last = compute.latest_row(timeseries)
    summary = results["simulation_summary"]

    # --- Row 1: current state -------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            metric_card(
                "Current demand",
                f"{last['actual_demand']:.1f} req/s",
                f"observed CPU {last['observed_cpu']:.1f}%",
                accent="blue",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        if live.available:
            pred_req = float(live.pred_req[-1])
            st.markdown(
                metric_card(
                    "Predicted demand",
                    f"{pred_req:.1f} req/s",
                    f"{live.horizon_min} min ahead (live forecaster)",
                    accent="blue",
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                metric_card(
                    "Predicted demand",
                    "N/A",
                    "live model not loaded in this environment",
                    accent="grey",
                ),
                unsafe_allow_html=True,
            )
    with c3:
        st.markdown(
            metric_card(
                "Active instances",
                f"{int(last['proactive_instances'])}",
                f"reactive baseline: {int(last['reactive_instances'])}",
                accent="blue",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        anomalous = bool(last["flagged_anomaly"])
        pill = status_pill("Anomalous", "bad") if anomalous else status_pill("Normal", "ok")
        st.markdown(
            metric_card("Anomaly status", pill, "Isolation Forest flag, latest minute", accent="red" if anomalous else "green"),
            unsafe_allow_html=True,
        )

    st.write("")
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        breach = last["proactive_latency_ms"] > results["assumptions"]["sla_latency_threshold_ms"]
        pill = status_pill("Breach", "bad") if breach else status_pill("Within SLA", "ok")
        st.markdown(
            metric_card("SLA status (proactive)", pill, f"{last['proactive_latency_ms']:.1f} ms latency", accent="red" if breach else "green"),
            unsafe_allow_html=True,
        )
    with c6:
        decision = compute.last_decision_label(timeseries, "proactive_instances")
        st.markdown(
            metric_card("Proactive scaling decision", decision, "last 5 simulated minutes", accent="blue"),
            unsafe_allow_html=True,
        )
    with c7:
        decision_r = compute.last_decision_label(timeseries, "reactive_instances")
        st.markdown(
            metric_card("Reactive scaling decision", decision_r, "last 5 simulated minutes", accent="amber"),
            unsafe_allow_html=True,
        )
    with c8:
        st.markdown(
            metric_card(
                "SLA violation rate",
                f"{summary['proactive_sla_violation_rate_pct']:.3f}%",
                f"reactive: {summary['reactive_sla_violation_rate_pct']:.3f}% (full test period)",
                accent="grey",
            ),
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown(
        f"""<div class="note-box blue">
        On the current held-out synthetic workload trace ({summary['minutes_simulated']:,} simulated minutes),
        {compute.headline_sentence(summary)}.
 See <b>Reactive vs Proactive</b> for the full comparison.
        </div>""",
        unsafe_allow_html=True,
    )

    if not live.available:
        with st.expander("Why is live forecasting unavailable?"):
            st.write(
                "The Overview and Workload Forecast pages try to load the "
                "trained forecaster (`outputs/models/forecaster.joblib`) and "
                "call it live for a fresh 15-minute-ahead prediction. That "
                "needs the backend's own dependencies (LightGBM, scikit-learn) "
                "installed in the environment running Streamlit. Everything "
                "else on this dashboard comes from the backend's saved "
                "`results.json` / `simulation_timeseries.csv` and does not "
                "need this."
            )
            st.code(live.reason or "unknown", language="text")
