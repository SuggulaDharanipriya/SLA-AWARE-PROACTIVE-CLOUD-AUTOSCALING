"""Phase 2: policy comparison + ablations on ONE shared test workload.

Every policy receives identical observed CPU, forecasts, anomaly flags and
demand, and is scored with the same simulated-latency and illustrative-cost
model. No parameter is tuned here; configuration comes from src/config.py
as-is. Latency is a queueing approximation and cost is illustrative --
neither is a measurement of a real cloud system.
"""

import json
import os
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.sla_engine import ReactivePolicy, HybridPolicy
from src.simulator import run_policy_comparison

POLICY_DESCRIPTIONS = OrderedDict([
    ("reactive_baseline", "Reactive baseline: CPU > threshold, no forecast."),
    ("predictive_only", "Forecast-driven only (anomaly-gated, pending-aware), NO reactive fallback."),
    ("hybrid", "Proposed: forecast + anomaly gate + reactive fallback, pending-aware."),
    ("hybrid_no_anomaly_gate", "Ablation: hybrid without the anomaly gate."),
    ("predictive_only_no_anomaly_gate", "Ablation: predictive-only without the anomaly gate."),
    ("hybrid_legacy_no_pending_awareness", "Ablation: Phase 1 hybrid logic (ignores capacity already being provisioned)."),
])


def policy_factories():
    return OrderedDict([
        ("reactive_baseline", lambda: ReactivePolicy()),
        ("predictive_only", lambda: HybridPolicy(use_reactive_fallback=False, pending_aware=True, name="predictive_only")),
        ("hybrid", lambda: HybridPolicy(pending_aware=True, name="hybrid")),
        ("hybrid_no_anomaly_gate", lambda: HybridPolicy(use_anomaly_gate=False, pending_aware=True, name="hybrid_no_anomaly_gate")),
        ("predictive_only_no_anomaly_gate", lambda: HybridPolicy(use_reactive_fallback=False, use_anomaly_gate=False, pending_aware=True, name="predictive_only_no_anomaly_gate")),
        ("hybrid_legacy_no_pending_awareness", lambda: HybridPolicy(pending_aware=False, name="hybrid_legacy_no_pending_awareness")),
    ])


def run_experiments(test_df, forecaster, detector, forecast_metrics=None, split_sizes=None):
    _, pred_req = forecaster.predict(test_df)
    flags = detector.predict(test_df)
    metrics, sims = run_policy_comparison(test_df, pred_req, flags, policy_factories())

    base = metrics["reactive_baseline"]
    for name, m in metrics.items():
        m["violation_count_vs_reactive"] = m["sla_violation_count"] - base["sla_violation_count"]
        m["instance_minutes_vs_reactive_pct"] = round(
            100 * (m["instance_minutes"] / base["instance_minutes"] - 1), 2)
        m["total_cost_vs_reactive_pct"] = round(
            100 * (m["total_cost_usd_illustrative"] / base["total_cost_usd_illustrative"] - 1), 2) \
            if base["total_cost_usd_illustrative"] else None

    report = {
        "schema": "phase2",
        "labels": {
            "latency": "SIMULATED via a queueing approximation; not measured on a real system.",
            "cost": "ILLUSTRATIVE assumed prices; not real cloud pricing.",
            "scope": "Single synthetic held-out test trace; no real-cloud performance is claimed.",
            "tuning": "No parameters were tuned on the test set; config values are unchanged.",
            "emergency_ops": "Scale-ups triggered by the observed-CPU threshold path (for the reactive baseline every scale-up is of this kind).",
            "oscillation": f"Consecutive opposite-direction operations within {config.OSCILLATION_WINDOW_MIN} min.",
            "hybrid_no_reactive_fallback": "Identical to predictive_only (hybrid minus fallback).",
        },
        "policy_descriptions": POLICY_DESCRIPTIONS,
        "split": split_sizes,
        "forecast_metrics": forecast_metrics,
        "policies": metrics,
        "assumptions": {
            "capacity_per_instance_rps": config.CAPACITY_PER_INSTANCE_RPS,
            "sla_latency_threshold_ms": config.SLA_LATENCY_THRESHOLD_MS,
            "provisioning_delay_min": config.PROVISIONING_DELAY_MIN,
            "forecast_horizon_min": config.HORIZON_STEPS,
            "min_instances": config.MIN_INSTANCES,
            "max_instances": config.MAX_INSTANCES,
            "cost_per_instance_minute_usd": config.COST_PER_INSTANCE_MINUTE_USD,
            "sla_penalty_per_violation_minute_usd": config.SLA_PENALTY_PER_VIOLATION_MINUTE_USD,
            "random_seed": config.RANDOM_SEED,
        },
    }
    return report, sims


def write_experiment_outputs(report):
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    jpath = os.path.join(config.REPORTS_DIR, "policy_comparison.json")
    with open(jpath, "w") as f:
        json.dump(report, f, indent=2, default=float)

    import pandas as pd
    csv_path = os.path.join(config.REPORTS_DIR, "policy_comparison.csv")
    pd.DataFrame(report["policies"]).T.rename_axis("policy").to_csv(csv_path)

    names = list(report["policies"])
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (key, title) in zip(axes, [
        ("sla_violation_count", "SLA violation minutes (simulated)"),
        ("instance_minutes", "Instance-minutes"),
        ("total_cost_usd_illustrative", "Total cost (USD, illustrative)"),
        ("oscillations", "Oscillations"),
    ]):
        vals = [report["policies"][n][key] for n in names]
        ax.barh(range(len(names)), vals, color="#2563eb")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names if ax is axes[0] else [], fontsize=7)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    ppath = os.path.join(config.PLOTS_DIR, "policy_comparison.png")
    fig.savefig(ppath, dpi=130)
    plt.close(fig)
    return jpath, csv_path, ppath
