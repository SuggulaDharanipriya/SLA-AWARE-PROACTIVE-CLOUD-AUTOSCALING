"""Dependency-light checks (need only numpy/pandas). Run: python tests/test_consistency.py
Does NOT need LightGBM/Streamlit, so it does not retrain or re-run the models."""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import config
from src.sla_engine import expected_latency_ms, ReactivePolicy, ProactivePolicy
from src.simulator import run_simulation, summarize


def test_saved_report_matches_timeseries():
    r = pd.read_csv(os.path.join(ROOT, "outputs/reports/simulation_timeseries.csv"))
    j = json.load(open(os.path.join(ROOT, "outputs/reports/results.json")))["simulation_summary"]
    assert summarize(r) == j


def test_saved_latency_and_violations_recomputable():
    r = pd.read_csv(os.path.join(ROOT, "outputs/reports/simulation_timeseries.csv"))
    for p in ("reactive", "proactive"):
        lat = np.array([expected_latency_ms(d, i) for d, i in zip(r.actual_demand, r[p + "_instances"])])
        rho = r.actual_demand / (r[p + "_instances"] * config.CAPACITY_PER_INSTANCE_RPS)
        assert (rho < 0.999).all()  # formula changes only above this
        assert np.allclose(lat, r[p + "_latency_ms"])
        assert ((lat > config.SLA_LATENCY_THRESHOLD_MS).astype(int) == r[p + "_violation"]).all()


class _StubF:
    def predict(self, df): return df["cpu_util"].to_numpy(), df["request_rate"].shift(-15).ffill().to_numpy()
class _StubA:
    def predict(self, df): return np.zeros(len(df), dtype=bool)


def test_both_policies_share_same_workload():
    n = 300
    df = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=n, freq="min"),
                       "cpu_util": np.linspace(10, 95, n), "request_rate": np.linspace(10, 150, n),
                       "is_anomaly": 0})
    res = run_simulation(df, _StubF(), _StubA())
    assert np.allclose(res.actual_demand, df.request_rate)
    assert (res.reactive_instances.between(config.MIN_INSTANCES, config.MAX_INSTANCES)).all()
    assert (res.proactive_instances.between(config.MIN_INSTANCES, config.MAX_INSTANCES)).all()


def test_provisioning_delay_respected():
    p = ReactivePolicy(); p.step(0, observed_cpu=95)
    assert p.instances == config.MIN_INSTANCES
    for t in range(1, config.PROVISIONING_DELAY_MIN): p.step(t, observed_cpu=50)
    assert p.instances == config.MIN_INSTANCES
    p.step(config.PROVISIONING_DELAY_MIN, observed_cpu=50)
    assert p.instances == config.MIN_INSTANCES + 1


def test_headline_sentence_tracks_numbers():
    from frontend.compute import headline_sentence
    s = dict(reactive_sla_violation_rate_pct=0.1, proactive_sla_violation_rate_pct=0.3,
             reactive_instance_minutes=100, proactive_instance_minutes=120)
    t = headline_sentence(s)
    assert "HIGHER" in t and "MORE" in t


# ---------------------------- Phase 2 tests ----------------------------
from src.sla_engine import HybridPolicy
from src.simulator import run_policy_comparison, count_oscillations
from src.preprocessing import load_and_clean, add_features, train_val_test_split


def test_split_has_no_target_leakage_across_boundaries():
    feat = add_features(load_and_clean())
    tr, va, te = train_val_test_split(feat)
    h = pd.Timedelta(minutes=config.HORIZON_STEPS * config.RESOLUTION_MINUTES)
    assert tr.timestamp.max() + h < va.timestamp.min()   # train targets stay in train
    assert va.timestamp.max() + h < te.timestamp.min()   # val targets stay in val
    assert tr.timestamp.is_monotonic_increasing and te.timestamp.is_monotonic_increasing
    # test segment is unchanged by the purge
    assert len(te) == len(feat) - (int(len(feat) * 10 / 15) + int(len(feat) * 2 / 15))


def _drive(policy, minutes, cpu, pred):
    for t in range(minutes):
        policy.step(t, observed_cpu=cpu, predicted_req_rps=pred, is_anomalous=False)
    return policy


def test_pending_aware_avoids_duplicate_scaleups():
    # forecast needs ~5 instances; start at MIN=3. Legacy keeps asking every
    # cooldown while capacity is merely pending; pending-aware stops once
    # active+pending covers the forecast.
    pred = 5 * config.CAPACITY_PER_INSTANCE_RPS * 0.9
    assert expected_latency_ms(pred, config.MIN_INSTANCES) > config.SLA_LATENCY_THRESHOLD_MS
    new = _drive(HybridPolicy(use_reactive_fallback=False, pending_aware=True), 40, 10, pred)
    old = _drive(HybridPolicy(use_reactive_fallback=False, pending_aware=False), 40, 10, pred)
    assert new.effective_instances() == new.instances  # nothing left pending
    assert sum(1 for o in new.ops if o[1] > 0) <= sum(1 for o in old.ops if o[1] > 0)
    assert new.instances <= old.instances


def test_pending_aware_no_duplicate_while_pending_covers_forecast():
    p = HybridPolicy(use_reactive_fallback=False, pending_aware=True)
    pred = 3 * config.CAPACITY_PER_INSTANCE_RPS * 0.9   # rho=0.9 at MIN instances -> breach forecast
    for t in range(config.PROVISIONING_DELAY_MIN):
        p.step(t, observed_cpu=10, predicted_req_rps=pred)
    assert sum(1 for o in p.ops if o[1] > 0) == 1       # pending +1 already covers it


def test_reactive_fallback_not_suppressed_by_pending():
    p = HybridPolicy(pending_aware=True)
    for t in range(0, 9):
        p.step(t, observed_cpu=95, predicted_req_rps=0.0)
    ups = [o for o in p.ops if o[1] > 0]
    assert len(ups) >= 3 and all(o[2] == "reactive" for o in ups)
    gaps = [b[0] - a[0] for a, b in zip(ups, ups[1:])]
    assert all(g >= config.PROACTIVE_SCALE_UP_COOLDOWN_MIN for g in gaps)  # cooldown respected


def test_max_instances_never_exceeded():
    p = HybridPolicy(pending_aware=True)
    for t in range(600):
        p.step(t, observed_cpu=99, predicted_req_rps=1e6)
        assert p.instances <= config.MAX_INSTANCES
        assert p.effective_instances() <= config.MAX_INSTANCES


def test_no_scale_down_while_scaleup_pending_and_min_respected():
    p = HybridPolicy(pending_aware=True)
    p.instances = 10
    p.pending = [[100, +1]]
    p.step(0, observed_cpu=5, predicted_req_rps=0.0)
    assert not [o for o in p.ops if o[1] < 0]
    q = HybridPolicy(pending_aware=True)
    for t in range(200): q.step(t, observed_cpu=5, predicted_req_rps=0.0)
    assert q.instances == config.MIN_INSTANCES


def test_latency_model_monotone_in_load():
    xs = np.linspace(0, 3 * 5 * config.CAPACITY_PER_INSTANCE_RPS, 2000)
    lat = [expected_latency_ms(x, 5) for x in xs]
    assert all(b >= a for a, b in zip(lat, lat[1:]))


def test_oscillation_counter():
    ops = [(0, 1, "x"), (10, -1, "x"), (100, 1, "x"), (200, -1, "x"), (210, 1, "x")]
    assert count_oscillations(ops, window=30) == 2


def _stub_df(n=600):
    x = np.linspace(0, 6 * np.pi, n)
    req = 40 + 35 * np.sin(x) ** 2
    return pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=n, freq="min"),
                         "cpu_util": np.clip(req / 100 * 100 * 0.9, 0, 100),
                         "request_rate": req, "is_anomaly": 0})


def test_policy_comparison_identical_inputs_and_keys():
    df = _stub_df()
    pred = df.request_rate.shift(-15).ffill().to_numpy()
    flags = np.zeros(len(df), dtype=bool)
    from src.experiments import policy_factories
    m, sims = run_policy_comparison(df, pred, flags, policy_factories())
    assert len(sims) == 6
    for k in ("sla_violation_count", "p95_latency_ms_simulated", "total_cost_usd_illustrative",
              "instance_minutes", "scale_up_ops", "scale_down_ops", "emergency_ops", "oscillations"):
        assert all(k in v for v in m.values())
    assert m["predictive_only"]["emergency_ops"] == 0       # no fallback => none
    assert all(len(s) == len(df) for s in sims.values())


def test_experiment_report_end_to_end_with_stub_models(tmp_dir=None):
    import tempfile
    from src import experiments
    df = _stub_df()
    class F:
        def predict(self, d): return d.cpu_util.to_numpy(), d.request_rate.shift(-15).ffill().to_numpy()
    class A:
        def predict(self, d): return np.zeros(len(d), dtype=bool)
    rep, _ = experiments.run_experiments(df, F(), A(), forecast_metrics={"stub": 1})
    assert rep["schema"] == "phase2" and "hybrid" in rep["policies"]
    old = (config.REPORTS_DIR, config.PLOTS_DIR)
    with tempfile.TemporaryDirectory() as d:
        config.REPORTS_DIR = os.path.join(d, "r"); config.PLOTS_DIR = os.path.join(d, "p")
        try:
            paths = experiments.write_experiment_outputs(rep)
            assert all(os.path.exists(p) for p in paths)
        finally:
            config.REPORTS_DIR, config.PLOTS_DIR = old


if __name__ == "__main__":
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("PASS", k)
            except Exception as e: fails += 1; print("FAIL", k, repr(e))
    sys.exit(fails)
