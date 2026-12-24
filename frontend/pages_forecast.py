import pandas as pd
import streamlit as st

from frontend import compute


def render(results, timeseries, live, window_minutes):
    st.subheader("Workload Forecast")
    st.caption(
        "Actual demand from the held-out test period, with the LightGBM "
        f"forecaster's own {results['assumptions']['forecast_horizon_min'] if results else 15}-minute-ahead "
        "prediction overlaid when the model is loaded live, and labelled "
        "anomaly points from the synthetic trace's ground truth."
    )

    if timeseries is None:
        st.warning("No simulation output found. Run the simulation first.")
        return

    view = compute.tail_window(timeseries, window_minutes)

    if live.available:
        # Align live predictions (computed over the full test_df) to the
        # same window by timestamp -- both come from the identical test
        # split, so a direct merge is safe and introduces no new numbers.
        pred_df = pd.DataFrame(
            {
                "timestamp": live.test_df["timestamp"].values,
                "predicted_demand": live.pred_req,
            }
        )
        view = view.merge(pred_df, on="timestamp", how="left")

    chart_cols = ["timestamp", "actual_demand"]
    if "predicted_demand" in view.columns:
        chart_cols.append("predicted_demand")

    chart_df = view.set_index("timestamp")[chart_cols[1:]]
    st.line_chart(chart_df, height=320)

    anomalies = view[view["true_anomaly"] == 1]
    if not anomalies.empty:
        st.caption(
            f"{len(anomalies)} ground-truth anomalous minute(s) in this window "
            f"(labelled at data-generation time, used for evaluation only)."
        )
        st.dataframe(
            anomalies[["timestamp", "actual_demand", "observed_cpu", "flagged_anomaly"]]
            .rename(columns={"flagged_anomaly": "detector_flagged_it"}),
            use_container_width=True,
            height=180,
        )
    else:
        st.caption("No ground-truth anomalies in this window.")

    if results:
        st.markdown("##### Forecaster accuracy (held-out test period)")
        fm = results["forecasting_metrics"]
        c1, c2, c3 = st.columns(3)
        c1.metric("CPU RMSE", f"{fm['cpu_rmse']:.2f}", f"{fm['cpu_rmse_improvement_pct']:.1f}% vs naive persistence")
        c2.metric("Request-rate RMSE", f"{fm['req_rmse']:.2f}", f"{fm['req_rmse_improvement_pct']:.1f}% vs naive persistence")
        c3.metric("CPU MAE", f"{fm['cpu_mae']:.2f}")
        st.caption(
            "\"Naive persistence\" means predicting the future value equals the "
            "current value -- the standard baseline a forecaster must beat to "
            "be useful (see src/forecasting_model.py:evaluate())."
        )

    if not live.available:
        st.info(
            "Live forecast overlay is unavailable in this environment "
            "(see Overview page for why); the chart still shows the real "
            "actual-demand trace from the simulation output."
        )
