"""
Turns simulation results + forecaster metrics into the plots and JSON
report used for the review submission.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config


def plot_scaling_comparison(results, out_path=None):
    out_path = out_path or os.path.join(config.PLOTS_DIR, "scaling_comparison.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    window = min(len(results), 2880)  # first 2 days for readability
    r = results.iloc[:window]

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    axes[0].plot(r["t"], r["actual_demand"], color="#333333", lw=0.8)
    axes[0].set_ylabel("Demand (req/s)")
    axes[0].set_title("Actual incoming demand")
    anomalies = r[r["true_anomaly"] == 1]
    axes[0].scatter(anomalies["t"], anomalies["actual_demand"],
                     color="crimson", s=8, label="labelled anomaly", zorder=5)
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].step(r["t"], r["reactive_instances"], where="post",
                 label="Reactive (baseline)", color="#d97706")
    axes[1].step(r["t"], r["proactive_instances"], where="post",
                 label="Proactive SLA-aware (proposed)", color="#2563eb")
    axes[1].set_ylabel("Active instances")
    axes[1].set_title("Scaling behaviour")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(r["t"], r["reactive_latency_ms"], color="#d97706", lw=0.8,
                 label="Reactive latency")
    axes[2].plot(r["t"], r["proactive_latency_ms"], color="#2563eb", lw=0.8,
                 label="Proactive latency")
    axes[2].axhline(config.SLA_LATENCY_THRESHOLD_MS, color="crimson",
                     ls="--", lw=1, label="SLA threshold")
    axes[2].set_ylabel("Latency (ms)")
    axes[2].set_xlabel("Minutes into test period")
    axes[2].set_title("Response latency vs SLA threshold")
    axes[2].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_metric_bars(summary, out_path=None):
    out_path = out_path or os.path.join(config.PLOTS_DIR, "metric_comparison.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    labels = ["Reactive", "Proactive"]
    colors = ["#d97706", "#2563eb"]

    pairs = [
        ("SLA violation rate (%)",
         [summary["reactive_sla_violation_rate_pct"], summary["proactive_sla_violation_rate_pct"]]),
        ("Avg. resource utilization (%)",
         [summary["reactive_avg_utilization_pct"], summary["proactive_avg_utilization_pct"]]),
        ("Estimated cost (USD)",
         [summary["reactive_estimated_cost_usd"], summary["proactive_estimated_cost_usd"]]),
    ]
    for ax, (title, values) in zip(axes, pairs):
        bars = ax.bar(labels, values, color=colors)
        ax.set_title(title, fontsize=10)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:g}",
                    ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def write_report(forecast_metrics, sim_summary, out_path=None):
    out_path = out_path or os.path.join(config.REPORTS_DIR, "results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    report = {
        "schema": "phase2",
        "forecasting_metrics": forecast_metrics,
        "simulation_summary": sim_summary,
        "assumptions": {
            "capacity_per_instance_rps": config.CAPACITY_PER_INSTANCE_RPS,
            "sla_latency_threshold_ms": config.SLA_LATENCY_THRESHOLD_MS,
            "provisioning_delay_min": config.PROVISIONING_DELAY_MIN,
            "forecast_horizon_min": config.HORIZON_STEPS,
            "cost_per_instance_minute_usd": config.COST_PER_INSTANCE_MINUTE_USD,
            "sla_penalty_per_violation_minute_usd": config.SLA_PENALTY_PER_VIOLATION_MINUTE_USD,
            "note": "Cost figures and capacity-per-instance are illustrative "
                     "assumptions for a synthetic-trace demo, not measured "
                     "cloud pricing.",
        },
    }
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=float)
    return out_path
