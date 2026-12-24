"""
Generates a synthetic, minute-resolution, multivariate cloud workload trace:
CPU utilisation, memory utilisation, and incoming request rate, with:
  - daily (diurnal) + weekly seasonality
  - smooth random drift
  - short traffic bursts (legitimate flash-crowd behaviour)
  - rarer, sharper "anomaly" events (DDoS-like / runaway-process-like)
    labelled with is_anomaly=1 for EVALUATION ONLY -- the anomaly detector
    never sees this column during training, since in the real system it
    would not exist either (it's unsupervised).

WHY SYNTHETIC DATA, NOT A DOWNLOADED TRACE:
Real traces (Google Cluster Data v3, Azure Public Dataset, NASA HTTP logs)
are tens of GB, hosted on infrastructure this offline pipeline has no route
to, and licensed for download through specific portals. Generating a
trace with the same statistical shape (diurnal/weekly cycles, heavy-tailed
bursts, rare anomalies) keeps the whole pipeline runnable end-to-end on a
laptop with no downloads, while being explicit that the numbers below are
illustrative, not measured. See README.md for how to swap in a real trace
in about 10 lines of code once you have one -- the model code does not
care where the CSV came from, only that it has the same columns.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config


def generate_trace(total_days=config.TOTAL_DAYS, seed=config.RANDOM_SEED):
    rng = np.random.default_rng(seed)
    n = total_days * 24 * 60  # minutes
    t = np.arange(n)

    # --- Seasonality -------------------------------------------------
    daily = 22 * np.sin(2 * np.pi * (t % 1440) / 1440 - np.pi / 2) + 22
    weekly_factor = 1.0 - 0.18 * (((t // 1440) % 7) >= 5)  # quieter weekends
    base_cpu = daily * weekly_factor

    # --- Slow random drift (so no two days are identical) ------------
    drift = np.cumsum(rng.normal(0, 0.03, n))
    drift -= drift.mean()
    drift = np.clip(drift, -8, 8)

    cpu = base_cpu + drift + 8  # baseline floor
    cpu += rng.normal(0, 1.5, n)  # sensor noise

    is_anomaly = np.zeros(n, dtype=int)

    # --- Legitimate traffic bursts (flash crowds) ---------------------
    n_bursts = int(n / 1440 * 1.4)  # ~1.4 bursts/day on average
    for _ in range(n_bursts):
        start = rng.integers(0, n - 40)
        dur = rng.integers(5, 25)
        amp = rng.uniform(20, 45)
        end = min(start + dur, n)
        ramp = np.linspace(0, 1, end - start)
        window = amp * np.sin(np.pi * ramp)  # smooth rise/fall
        cpu[start:end] += window

    # --- Rarer anomaly events (DDoS-like / stuck-process-like) --------
    n_anomalies = max(1, int(n / 1440 * 0.35))  # ~1 every ~3 days
    for _ in range(n_anomalies):
        start = rng.integers(0, n - 60)
        dur = rng.integers(10, 35)
        end = min(start + dur, n)
        amp = rng.uniform(35, 60)
        cpu[start:end] += amp
        is_anomaly[start:end] = 1

    cpu = np.clip(cpu, 1, 100)

    # --- Memory: correlated with CPU, slower-moving, own noise --------
    mem = 30 + 0.55 * cpu + rng.normal(0, 3, n)
    mem = pd.Series(mem).rolling(5, min_periods=1).mean().to_numpy()
    mem = np.clip(mem, 5, 100)

    # --- Request rate: driven by CPU (this is the demand signal the
    # SLA/queueing model uses), with its own multiplicative noise --------
    req_rate = (cpu / 100.0) * rng.uniform(55, 65) * 1.0
    req_rate *= rng.normal(1.0, 0.05, n)
    req_rate = np.clip(req_rate, 0.5, None)

    ts = pd.date_range("2026-01-01", periods=n, freq="min")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "cpu_util": cpu,
            "mem_util": mem,
            "request_rate": req_rate,
            "is_anomaly": is_anomaly,
        }
    )
    return df


if __name__ == "__main__":
    os.makedirs(config.DATA_DIR, exist_ok=True)
    df = generate_trace()
    df.to_csv(config.RAW_DATA_PATH, index=False)
    print(f"Wrote {len(df):,} rows ({len(df)/1440:.1f} days) to {config.RAW_DATA_PATH}")
    print(f"Anomalous minutes: {df['is_anomaly'].sum()} "
          f"({100*df['is_anomaly'].mean():.2f}% of trace)")
