import streamlit as st

from frontend import compute
from frontend.styles import metric_card


def render(results, timeseries, window_minutes, policy_view):
    st.subheader("Scaling Decision")
    st.caption(
        "Active instance count over time under the reactive baseline "
        "(scales on the current observed CPU) versus the proactive "
        "SLA-aware engine (scales on the forecast, gated by the anomaly "
        "filter, with a reactive fallback for un-forecastable bursts)."
    )

    if timeseries is None:
        st.warning("No simulation output found. Run the simulation first.")
        return

    view = compute.tail_window(timeseries, window_minutes)
    last = compute.latest_row(timeseries)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            metric_card("Reactive instances (now)", f"{int(last['reactive_instances'])}", "CPU-threshold baseline", accent="amber"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            metric_card("Proactive instances (now)", f"{int(last['proactive_instances'])}", "forecast + anomaly-gated", accent="blue"),
            unsafe_allow_html=True,
        )

    st.write("")
    cols = []
    if policy_view in ("Reactive", "Both"):
        cols.append("reactive_instances")
    if policy_view in ("Proactive", "Both"):
        cols.append("proactive_instances")
    chart_df = view.set_index("timestamp")[cols]
    st.line_chart(chart_df, height=300)

    st.markdown("##### Scaling events in this window")
    tab1, tab2 = st.tabs(["Proactive", "Reactive"])
    with tab1:
        ev = compute.scaling_events(view, "proactive_instances")
        if ev.empty:
            st.caption("No scaling events in this window.")
        else:
            st.dataframe(ev, use_container_width=True, height=220)
    with tab2:
        ev = compute.scaling_events(view, "reactive_instances")
        if ev.empty:
            st.caption("No scaling events in this window.")
        else:
            st.dataframe(ev, use_container_width=True, height=220)

    with st.expander("How each policy decides (from src/sla_engine.py)"):
        st.markdown(
            """
**Reactive baseline** -- scales up when the *current* observed CPU exceeds
80%, scales down when it drops below 35% (and the instance count is above
the configured minimum). Asymmetric cooldowns: fast to scale up (3 min),
slow to scale down (15 min), matching common real-world autoscaler
defaults such as Kubernetes HPA.

**Proactive SLA-aware policy** -- two triggers:
- *Predictive path (primary):* forecasts request rate `HORIZON_STEPS`
  minutes ahead, estimates the resulting latency, and scales up **before**
  the SLA threshold would be breached -- but only if the anomaly detector
  does **not** flag the current point, so a transient spike doesn't cause
  unnecessary pre-provisioning.
- *Reactive fallback (safety net):* the same current-CPU trigger as the
  baseline, deliberately **not** gated by the anomaly filter -- because a
  genuinely unpredictable, no-precursor burst cannot be forecast by any
  model, and the system should never be slower to react than the baseline
  during a real, ongoing overload.

Scale-down for the proactive policy only follows the (gated) predictive
signal, so an anomalous reading is never trusted to justify shedding
capacity either.
            """
        )
