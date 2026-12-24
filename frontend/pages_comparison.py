import os

import streamlit as st

from frontend import compute, data_access


def render(results):
    st.subheader("Reactive vs Proactive")
    st.caption(
        "Both policies were simulated against the exact same held-out test "
        "traffic (same demand, same anomaly events) so the comparison is "
        "apples-to-apples. Numbers below are read directly from "
        "outputs/reports/results.json -- nothing here is recalculated or "
        "adjusted by the dashboard."
    )

    if results is None:
        st.warning("No simulation output found. Run the simulation first.")
        return

    s = results["simulation_summary"]

    rows = [
        ("SLA violation rate", f"{s['reactive_sla_violation_rate_pct']:.3f}%", f"{s['proactive_sla_violation_rate_pct']:.3f}%"),
        ("Average latency", f"{s['reactive_avg_latency_ms']:.2f} ms", f"{s['proactive_avg_latency_ms']:.2f} ms"),
        ("Average utilization", f"{s['reactive_avg_utilization_pct']:.2f}%", f"{s['proactive_avg_utilization_pct']:.2f}%"),
        ("Instance-minutes", f"{s['reactive_instance_minutes']:,}", f"{s['proactive_instance_minutes']:,}"),
        ("Estimated cost (illustrative)", f"${s['reactive_estimated_cost_usd']:.2f}", f"${s['proactive_estimated_cost_usd']:.2f}"),
    ]
    st.table(
        {
            "Metric": [r[0] for r in rows],
            "Reactive (baseline)": [r[1] for r in rows],
            "Proactive (proposed)": [r[2] for r in rows],
        }
    )

    # Self-computed from the same numbers shown above -- recalculated every
    # time this page renders, so it can never go stale relative to results.json.
    st.markdown(
        f"""<div class="note-box">
        <b>Measured result:</b> {compute.headline_sentence(s)}
        on the current held-out synthetic workload trace ({s['minutes_simulated']:,} minutes).
        Measured SLA violation reduction: {s['sla_violation_reduction_pct']:.1f}%.
        </div>""",
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(
        f"""<div class="note-box blue">
        {results['assumptions']['note']}
        </div>""",
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown("##### Backend-generated report figures")
    st.caption(
        "These are the exact PNGs written by src/evaluate.py during "
        "run_simulation.py -- not redrawn by the dashboard."
    )
    plots = data_access.plots_available()
    col1, col2 = st.columns(2)
    with col1:
        if plots["scaling_comparison"]:
            st.image(plots["scaling_comparison"], caption="scaling_comparison.png", use_container_width=True)
        else:
            st.caption("scaling_comparison.png not found.")
    with col2:
        if plots["metric_comparison"]:
            st.image(plots["metric_comparison"], caption="metric_comparison.png", use_container_width=True)
        else:
            st.caption("metric_comparison.png not found.")

    with st.expander("Assumptions behind these numbers"):
        a = results["assumptions"]
        st.markdown(
            f"""
- Capacity per instance: **{a['capacity_per_instance_rps']:.1f} req/s** (calibrated assumption, not a measured figure)
- SLA latency threshold: **{a['sla_latency_threshold_ms']:.0f} ms**
- Provisioning delay: **{a['provisioning_delay_min']} min**
- Forecast horizon: **{a['forecast_horizon_min']} min**
- Cost per instance-minute: **${a['cost_per_instance_minute_usd']:.4f}** (illustrative)
- SLA penalty per violation-minute: **${a['sla_penalty_per_violation_minute_usd']:.2f}** (illustrative)
            """
        )
