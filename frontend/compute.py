"""Derived-but-not-invented helpers over the backend's real output data.

Every function here only reorganizes numbers that already exist in
outputs/reports/simulation_timeseries.csv or results.json -- nothing is
estimated, smoothed, or guessed to fill a gap.
"""

import pandas as pd


def latest_row(df: pd.DataFrame) -> pd.Series:
    return df.iloc[-1]


def scaling_events(df: pd.DataFrame, instances_col: str) -> pd.DataFrame:
    """Every minute where the given policy's active instance count changed
    versus the previous minute -- computed directly from the timeseries,
    not simulated separately."""
    d = df[["timestamp", "t", instances_col]].copy()
    d["prev"] = d[instances_col].shift(1)
    changed = d[d[instances_col] != d["prev"]].copy()
    changed = changed[changed["prev"].notna()]
    changed["delta"] = (changed[instances_col] - changed["prev"]).astype(int)
    changed["direction"] = changed["delta"].apply(lambda x: "Scale up" if x > 0 else "Scale down")
    return changed[["timestamp", "t", "prev", instances_col, "delta", "direction"]].rename(
        columns={"prev": "from_instances", instances_col: "to_instances"}
    )


def anomaly_stats(df: pd.DataFrame) -> dict:
    n = len(df)
    flagged = int(df["flagged_anomaly"].sum())
    true = int(df["true_anomaly"].sum())
    return {
        "n_minutes": n,
        "flagged_count": flagged,
        "flagged_pct": round(100 * flagged / n, 3) if n else 0.0,
        "true_count": true,
        "true_pct": round(100 * true / n, 3) if n else 0.0,
    }


def tail_window(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if minutes <= 0 or minutes >= len(df):
        return df
    return df.iloc[-minutes:].reset_index(drop=True)


def head_window(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if minutes <= 0 or minutes >= len(df):
        return df
    return df.iloc[:minutes].reset_index(drop=True)


def last_decision_label(df: pd.DataFrame, instances_col: str, lookback: int = 5) -> str:
    """Describes the most recent scaling action for a policy within the
    last `lookback` minutes, or 'Holding steady' if none."""
    events = scaling_events(df.tail(lookback + 1), instances_col)
    if events.empty:
        return "Holding steady"
    last = events.iloc[-1]
    return f"{last['direction']} ({int(last['from_instances'])} -> {int(last['to_instances'])})"


def headline_sentence(s: dict) -> str:
    """Plain-text headline derived from the summary numbers, so the wording
    always matches results.json (never a hardcoded claim)."""
    rv = s["reactive_sla_violation_rate_pct"]
    pv = s["proactive_sla_violation_rate_pct"]
    rim = s["reactive_instance_minutes"]
    pim = s["proactive_instance_minutes"]
    if abs(pv - rv) < 1e-9:
        viol = f"matched the reactive baseline's SLA violation rate ({pv:.3f}% vs {rv:.3f}%)"
    elif pv < rv:
        viol = f"had a lower SLA violation rate than the reactive baseline ({pv:.3f}% vs {rv:.3f}%)"
    else:
        viol = f"had a HIGHER SLA violation rate than the reactive baseline ({pv:.3f}% vs {rv:.3f}%)"
    diff = rim - pim
    if diff > 0:
        res = f"while using {diff:,} fewer instance-minutes ({100 * diff / rim:.1f}% less)"
    elif diff < 0:
        res = f"while using {-diff:,} MORE instance-minutes ({100 * -diff / pim:.1f}% more)"
    else:
        res = "with identical instance-minutes"
    return f"the proactive policy {viol} {res}"
