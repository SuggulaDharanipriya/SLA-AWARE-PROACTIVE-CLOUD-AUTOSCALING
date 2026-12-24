import streamlit as st

from frontend import compute
from frontend.styles import metric_card, status_pill


def render(results, timeseries, window_minutes):
    st.subheader("Anomaly Detection")
    st.caption(
        "Isolation Forest (src/anomaly_detector.py), trained unsupervised "
        "on normal-period features only, filters transient spikes / "
        "DDoS-like bursts out of the proactive policy's predictive "
        "scaling trigger so it doesn't over-provision ahead of noise."
    )

    if timeseries is None:
        st.warning("No simulation output found. Run the simulation first.")
        return

    last = compute.latest_row(timeseries)
    stats = compute.anomaly_stats(timeseries)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        anomalous = bool(last["flagged_anomaly"])
        pill = status_pill("Anomalous", "bad") if anomalous else status_pill("Normal", "ok")
        st.markdown(
            metric_card("Latest minute", pill, "", accent="red" if anomalous else "green"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            metric_card("Flagged anomalies", f"{stats['flagged_count']:,}", f"{stats['flagged_pct']:.3f}% of test period", accent="grey"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            metric_card("Ground-truth anomalies", f"{stats['true_count']:,}", f"{stats['true_pct']:.3f}% of test period", accent="grey"),
            unsafe_allow_html=True,
        )
    with c4:
        if results:
            summary = results["simulation_summary"]
            st.markdown(
                metric_card(
                    "Precision / recall",
                    f"{summary['anomaly_filter_precision']:.3f} / {summary['anomaly_filter_recall']:.3f}",
                    "vs. synthetic ground-truth labels",
                    accent="blue",
                ),
                unsafe_allow_html=True,
            )

    st.write("")
    view = compute.tail_window(timeseries, window_minutes)
    chart_df = view.set_index("timestamp")[["actual_demand"]].copy()
    st.line_chart(chart_df, height=280)
    flagged = view[view["flagged_anomaly"] == 1]
    if not flagged.empty:
        st.caption(f"{len(flagged)} minute(s) flagged as anomalous in this window:")
        st.dataframe(
            flagged[["timestamp", "actual_demand", "observed_cpu", "true_anomaly"]],
            use_container_width=True,
            height=180,
        )
    else:
        st.caption("No anomalies flagged in this window.")

    with st.expander("Why precision/recall isn't near 1.0, and why that's expected"):
        st.write(
            "The detector is unsupervised -- it never sees the `is_anomaly` "
            "ground-truth label during training, only raw feature "
            "statistics (utilisation, rate-of-change, second derivative). "
            "The ground-truth labels exist purely so this evaluation can "
            "check the detector's precision/recall after the fact, which "
            "mirrors a real deployment where true anomaly labels generally "
            "don't exist either."
        )
