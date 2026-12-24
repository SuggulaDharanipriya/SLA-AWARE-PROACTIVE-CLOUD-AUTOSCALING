import pandas as pd
import streamlit as st

COLS = [
    ("sla_violation_count", "SLA viol. (min)"),
    ("sla_violation_rate_pct", "Viol. rate %"),
    ("avg_latency_ms_simulated", "Avg lat. ms (sim)"),
    ("p95_latency_ms_simulated", "p95 lat. ms (sim)"),
    ("instance_minutes", "Instance-min"),
    ("total_cost_usd_illustrative", "Cost $ (illustr.)"),
    ("scale_up_ops", "Scale-ups"),
    ("scale_down_ops", "Scale-downs"),
    ("emergency_ops", "Emergency ops"),
    ("oscillations", "Oscillations"),
]


def render(policy_report):
    st.subheader("Policy Comparison & Ablations")
    if policy_report is None:
        st.warning(
            "No policy_comparison.json found. Run `python run_simulation.py` "
            "(after `python train.py`) to generate it. Nothing is shown "
            "until real results exist."
        )
        return

    lab = policy_report["labels"]
    st.caption(
        f"{lab['latency']} {lab['cost']} {lab['scope']} {lab['tuning']}"
    )

    pols = policy_report["policies"]
    df = pd.DataFrame(pols).T[[c for c, _ in COLS]]
    df.columns = [n for _, n in COLS]
    st.dataframe(df, use_container_width=True)

    st.markdown("##### Policy definitions")
    for k, v in policy_report["policy_descriptions"].items():
        st.markdown(f"- **{k}** -- {v}")

    # Data-driven reading of the table (no hardcoded verdicts).
    base = pols["reactive_baseline"]
    hyb = pols.get("hybrid")
    if hyb:
        dv = hyb["sla_violation_count"] - base["sla_violation_count"]
        dc = hyb["total_cost_usd_illustrative"] - base["total_cost_usd_illustrative"]
        st.info(
            f"Hybrid vs reactive baseline on this trace: SLA violation minutes "
            f"{hyb['sla_violation_count']} vs {base['sla_violation_count']} ({dv:+d}); "
            f"illustrative total cost ${hyb['total_cost_usd_illustrative']:.2f} vs "
            f"${base['total_cost_usd_illustrative']:.2f} ({dc:+.2f})."
        )

    fm = policy_report.get("forecast_metrics")
    if fm:
        with st.expander("Forecast errors (held-out test period)"):
            st.json(fm)
    sp = policy_report.get("split")
    if sp:
        st.caption(f"Split rows: {sp}")
    with st.expander("Metric definitions"):
        st.write(lab["emergency_ops"])
        st.write(lab["oscillation"])
        st.write(lab["hybrid_no_reactive_fallback"])
