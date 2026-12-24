"""
Minute-by-minute simulation of the test-period workload under two
independent scaling policies (reactive baseline vs proposed proactive
SLA-aware engine), so their outcomes are directly comparable on the exact
same traffic, including the exact same anomaly events.

For each minute t:
  1. Each policy's step() may enqueue a scale up/down (reactive reacts to
     the CURRENT observed CPU; proactive reacts to the model's forecast of
     load HORIZON_STEPS ahead, gated by the anomaly detector).
  2. Any previously-queued change whose provisioning delay has elapsed
     becomes active capacity.
  3. Actual response latency is computed from the REAL demand at t against
     whatever capacity that policy currently has active -- this is what
     makes the comparison fair: both policies are judged against the same
     ground-truth traffic, not against their own predictions.
"""

import numpy as np
import pandas as pd

from src import config
from src.sla_engine import ReactivePolicy, ProactivePolicy, HybridPolicy, expected_latency_ms


def simulate_policy(policy, test_df, pred_req, anomaly_flags):
    """Run ONE policy over the test period. Every policy gets identical
    inputs (observed CPU, forecast, anomaly flag) and is judged against the
    same ground-truth demand with the same latency model."""
    test_df = test_df.reset_index(drop=True)
    cpu = test_df["cpu_util"].to_numpy(dtype=float)
    demand = test_df["request_rate"].to_numpy(dtype=float)
    rows = []
    for t in range(len(test_df)):
        policy.step(t, observed_cpu=float(cpu[t]),
                    predicted_req_rps=float(pred_req[t]),
                    is_anomalous=bool(anomaly_flags[t]))
        lat = expected_latency_ms(float(demand[t]), policy.instances)
        rows.append((t, policy.instances, policy.pending_up(), lat,
                     int(lat > config.SLA_LATENCY_THRESHOLD_MS)))
    return pd.DataFrame(rows, columns=["t", "instances", "pending_up",
                                       "latency_ms", "violation"])


def run_simulation(test_df, forecaster, anomaly_detector):
    """Legacy two-policy result table (reactive baseline vs default hybrid),
    same schema as Phase 1 so the dashboard keeps working."""
    test_df = test_df.reset_index(drop=True)
    pred_cpu, pred_req = forecaster.predict(test_df)
    flags = anomaly_detector.predict(test_df)

    rea = simulate_policy(ReactivePolicy(), test_df, pred_req, flags)
    pro = simulate_policy(ProactivePolicy(), test_df, pred_req, flags)

    return pd.DataFrame(dict(
        t=rea["t"],
        timestamp=test_df["timestamp"],
        actual_demand=test_df["request_rate"].astype(float),
        observed_cpu=test_df["cpu_util"].astype(float),
        true_anomaly=test_df["is_anomaly"].astype(int),
        flagged_anomaly=np.asarray(flags).astype(int),
        reactive_instances=rea["instances"],
        proactive_instances=pro["instances"],
        reactive_latency_ms=rea["latency_ms"],
        proactive_latency_ms=pro["latency_ms"],
        reactive_violation=rea["violation"],
        proactive_violation=pro["violation"],
    ))


def count_oscillations(ops, window=None):
    """Consecutive requested operations of opposite sign within `window`
    minutes (scale-up then scale-down, or the reverse)."""
    window = config.OSCILLATION_WINDOW_MIN if window is None else window
    ops = sorted(ops, key=lambda o: o[0])
    return sum(1 for a, b in zip(ops, ops[1:])
               if a[1] * b[1] < 0 and (b[0] - a[0]) <= window)


def policy_metrics(sim, policy):
    """Metrics for one policy. Latency is SIMULATED by a queueing
    approximation and cost is ILLUSTRATIVE -- neither is measured."""
    n = len(sim)
    ups = [o for o in policy.ops if o[1] > 0]
    downs = [o for o in policy.ops if o[1] < 0]
    inst_min = int(sim["instances"].sum())
    viol = int(sim["violation"].sum())
    infra = inst_min * config.COST_PER_INSTANCE_MINUTE_USD
    penalty = viol * config.SLA_PENALTY_PER_VIOLATION_MINUTE_USD
    return {
        "minutes": n,
        "sla_violation_count": viol,
        "sla_violation_rate_pct": round(100 * viol / n, 3),
        "avg_latency_ms_simulated": round(float(sim["latency_ms"].mean()), 2),
        "p95_latency_ms_simulated": round(float(sim["latency_ms"].quantile(0.95)), 2),
        "max_latency_ms_simulated": round(float(sim["latency_ms"].max()), 2),
        "instance_minutes": inst_min,
        "avg_instances": round(inst_min / n, 3),
        "infra_cost_usd_illustrative": round(infra, 2),
        "sla_penalty_usd_illustrative": round(penalty, 2),
        "total_cost_usd_illustrative": round(infra + penalty, 2),
        "scale_up_ops": len(ups),
        "scale_down_ops": len(downs),
        "emergency_ops": sum(1 for o in ups if o[2] == "reactive"),
        "predictive_scale_up_ops": sum(1 for o in ups if o[2] == "predictive"),
        "oscillations": count_oscillations(policy.ops),
    }


def run_policy_comparison(test_df, pred_req, anomaly_flags, factories):
    """factories: ordered dict name -> zero-arg callable returning a fresh
    policy. All policies see the identical workload, forecasts and flags."""
    test_df = test_df.reset_index(drop=True)
    metrics, sims = {}, {}
    for name, make in factories.items():
        policy = make()
        sim = simulate_policy(policy, test_df, pred_req, anomaly_flags)
        metrics[name] = policy_metrics(sim, policy)
        sims[name] = sim
    return metrics, sims


def summarize(results):
    n = len(results)
    cap = config.CAPACITY_PER_INSTANCE_RPS

    def util(instances_col):
        return (results["actual_demand"] / (results[instances_col] * cap)).clip(upper=1.5)

    reactive_util = util("reactive_instances")
    proactive_util = util("proactive_instances")

    reactive_cost = (
        results["reactive_instances"].sum() * config.COST_PER_INSTANCE_MINUTE_USD
        + results["reactive_violation"].sum() * config.SLA_PENALTY_PER_VIOLATION_MINUTE_USD
    )
    proactive_cost = (
        results["proactive_instances"].sum() * config.COST_PER_INSTANCE_MINUTE_USD
        + results["proactive_violation"].sum() * config.SLA_PENALTY_PER_VIOLATION_MINUTE_USD
    )

    reactive_viol_rate = 100 * results["reactive_violation"].mean()
    proactive_viol_rate = 100 * results["proactive_violation"].mean()

    # Anomaly-filter quality against the ground-truth synthetic labels
    tp = ((results["flagged_anomaly"] == 1) & (results["true_anomaly"] == 1)).sum()
    fp = ((results["flagged_anomaly"] == 1) & (results["true_anomaly"] == 0)).sum()
    fn = ((results["flagged_anomaly"] == 0) & (results["true_anomaly"] == 1)).sum()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    summary = {
        "minutes_simulated": n,
        "reactive_sla_violation_rate_pct": round(reactive_viol_rate, 3),
        "proactive_sla_violation_rate_pct": round(proactive_viol_rate, 3),
        "sla_violation_reduction_pct": round(
            100 * (1 - proactive_viol_rate / reactive_viol_rate), 2
        ) if reactive_viol_rate > 0 else 0.0,
        "reactive_avg_latency_ms": round(results["reactive_latency_ms"].mean(), 2),
        "proactive_avg_latency_ms": round(results["proactive_latency_ms"].mean(), 2),
        "reactive_avg_utilization_pct": round(100 * reactive_util.mean(), 2),
        "proactive_avg_utilization_pct": round(100 * proactive_util.mean(), 2),
        "reactive_instance_minutes": int(results["reactive_instances"].sum()),
        "proactive_instance_minutes": int(results["proactive_instances"].sum()),
        "reactive_estimated_cost_usd": round(reactive_cost, 2),
        "proactive_estimated_cost_usd": round(proactive_cost, 2),
        "anomaly_filter_precision": round(precision, 3),
        "anomaly_filter_recall": round(recall, 3),
    }
    return summary
