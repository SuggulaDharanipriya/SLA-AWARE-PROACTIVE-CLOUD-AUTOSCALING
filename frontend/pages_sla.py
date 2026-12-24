import streamlit as st

from frontend import compute, data_access
from frontend.styles import metric_card, status_pill


def render(results, timeseries, live, window_minutes, policy_view):
    st.subheader("SLA Monitoring")
    st.caption(
        "Estimated response latency (M/M/1-style queueing approximation, "
        "src/sla_engine.py) versus the configured SLA threshold, for the "
        "same held-out test traffic under both policies."
    )

    if timeseries is None or results is None:
        st.warning("No simulation output found. Run the simulation first.")
        return

    threshold = results["assumptions"]["sla_latency_threshold_ms"]
    summary = results["simulation_summary"]
    last = compute.latest_row(timeseries)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            metric_card("SLA threshold", f"{threshold:.0f} ms", "configured latency ceiling", accent="grey"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            metric_card("Reactive latency (now)", f"{last['reactive_latency_ms']:.1f} ms", f"avg over test period: {summary['reactive_avg_latency_ms']:.2f} ms", accent="amber"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            metric_card("Proactive latency (now)", f"{last['proactive_latency_ms']:.1f} ms", f"avg over test period: {summary['proactive_avg_latency_ms']:.2f} ms", accent="blue"),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            metric_card(
                "SLA violation rate",
                f"{summary['proactive_sla_violation_rate_pct']:.3f}%",
                f"reactive: {summary['reactive_sla_violation_rate_pct']:.3f}%",
                accent="red" if summary["proactive_sla_violation_rate_pct"] > 0 else "green",
            ),
            unsafe_allow_html=True,
        )

    st.write("")
    view = compute.tail_window(timeseries, window_minutes)
    cols = []
    if policy_view in ("Reactive", "Both"):
        cols.append("reactive_latency_ms")
    if policy_view in ("Proactive", "Both"):
        cols.append("proactive_latency_ms")
    chart_df = view.set_index("timestamp")[cols].copy()
    chart_df["SLA threshold"] = threshold
    st.line_chart(chart_df, height=320)

    st.write("")
    st.markdown("##### Predicted SLA risk (live forecaster)")
    if live.available:
        pred_req_next = float(live.pred_req[-1])
        current_instances = int(last["proactive_instances"])
        predicted_latency = data_access.expected_latency_ms(pred_req_next, current_instances)
        if predicted_latency is not None:
            at_risk = predicted_latency > threshold
            pill = status_pill("Predicted breach", "bad") if at_risk else status_pill("Predicted OK", "ok")
            st.markdown(
                metric_card(
                    f"Predicted latency in {live.horizon_min} min",
                    f"{predicted_latency:.1f} ms",
                    f"at current instance count ({current_instances}) -- {pill}",
                    accent="red" if at_risk else "green",
                ),
                unsafe_allow_html=True,
            )
        else:
            st.caption("Could not compute predicted latency (src.sla_engine not importable).")
    else:
        st.info(
            "Predicted SLA risk needs the live forecaster (see Overview page "
            "for why it may be unavailable in this environment). The "
            "measured latency above is always from the real simulation "
            "output regardless."
        )
