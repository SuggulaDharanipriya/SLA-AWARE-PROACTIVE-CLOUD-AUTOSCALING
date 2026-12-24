import streamlit as st


def render():
    st.subheader("Project Information")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Team")
        st.markdown(
            """
- **Suggula Dharani Priya** -- Team Lead
- **Kommi Reshma Chowdary**
- **Kanthury Hena**
            """
        )
    with c2:
        st.markdown("##### Technologies")
        st.markdown(
            """
- Python
- LightGBM
- Isolation Forest (scikit-learn)
- Pandas / NumPy
- Matplotlib
- Streamlit
            """
        )

    st.write("")
    st.markdown("##### About this project")
    st.write(
        "SLA-Aware Proactive Cloud Autoscaler is a B.Tech capstone project "
        "that compares a classic reactive (CPU-threshold) autoscaler against "
        "a proposed proactive, SLA-aware policy. The proactive policy "
        "forecasts load 15 minutes ahead with LightGBM, filters the forecast "
        "trigger through an Isolation Forest anomaly detector so transient "
        "spikes don't cause unnecessary scaling, and keeps a reactive "
        "fallback so it is never slower to respond than the baseline during "
        "a genuinely unpredictable burst."
    )
    st.write(
        "All results shown throughout this dashboard come from a synthetic, "
        "minute-resolution workload trace generated to have realistic "
        "diurnal/weekly seasonality, legitimate traffic bursts, and rarer "
        "DDoS-like anomalies -- not a live cloud account. Cost figures are "
        "an illustrative simulation assumption, not measured cloud billing."
    )
