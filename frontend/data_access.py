"""
Frontend <-> backend integration layer.

DESIGN NOTE (read this before editing):
This module never re-implements or duplicates any backend logic (no
re-written LightGBM training, no re-written SLA/queueing formulas, no
re-written simulator). It only:

  1. Reads the existing backend OUTPUT FILES that run_simulation.py already
     writes (outputs/reports/results.json, outputs/reports/
     simulation_timeseries.csv, outputs/plots/*.png). This is the primary,
     always-available data source and is what every dashboard number is
     based on.

  2. OPTIONALLY imports the existing trained models (src.forecasting_model,
     src.anomaly_detector) and the existing feature pipeline
     (src.preprocessing) to run them live, purely to enrich the "current /
     predicted" view with a fresh forecast. If the backend's own
     dependencies (e.g. lightgbm) are not importable in whatever
     environment is running the dashboard, this degrades gracefully to
     "live inference unavailable" -- it never fabricates numbers to fill
     the gap.

  3. OPTIONALLY re-runs the existing backend entry points (train.py,
     run_simulation.py) as subprocesses -- exactly the same commands you'd
     type at a terminal -- so the "Run Simulation" / "Retrain" buttons
     cannot drift from the real CLI behaviour.

Nothing here changes any file under src/, data/, or outputs/ except by
calling the backend's own scripts, which is exactly what a person running
`python run_simulation.py` by hand would also do.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Paths (mirrors src/config.py's own layout so the dashboard can locate
# backend outputs even before we know whether src/ is importable).
# ---------------------------------------------------------------------------
FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(FRONTEND_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
PLOTS_DIR = os.path.join(OUTPUTS_DIR, "plots")
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")

RESULTS_JSON_PATH = os.path.join(REPORTS_DIR, "results.json")
TIMESERIES_CSV_PATH = os.path.join(REPORTS_DIR, "simulation_timeseries.csv")
POLICY_JSON_PATH = os.path.join(REPORTS_DIR, "policy_comparison.json")
SCALING_PLOT_PATH = os.path.join(PLOTS_DIR, "scaling_comparison.png")
METRIC_PLOT_PATH = os.path.join(PLOTS_DIR, "metric_comparison.png")

TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, "train.py")
SIMULATE_SCRIPT = os.path.join(PROJECT_ROOT, "run_simulation.py")


# ---------------------------------------------------------------------------
# Backend importability (only affects the OPTIONAL live-inference panel)
# ---------------------------------------------------------------------------
def backend_import_status() -> dict:
    """Try importing the backend config + sla_engine (lightweight, no ML
    deps) and, separately, the ML modules (which need lightgbm / sklearn).
    Returns a dict describing what is available, never raises."""
    status = {
        "config_importable": False,
        "ml_importable": False,
        "error": None,
    }
    try:
        from src import config  # noqa: F401
        from src import sla_engine  # noqa: F401
        status["config_importable"] = True
    except Exception as exc:  # pragma: no cover - defensive
        status["error"] = f"{type(exc).__name__}: {exc}"
        return status

    try:
        from src.forecasting_model import WorkloadForecaster  # noqa: F401
        from src.anomaly_detector import AnomalyDetector  # noqa: F401
        from src.preprocessing import build_dataset  # noqa: F401
        status["ml_importable"] = True
    except Exception as exc:  # pragma: no cover - defensive
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def file_version(path: str) -> float:
    """Modification time used as a cache-busting key. 0 if missing."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


# ---------------------------------------------------------------------------
# Reading existing backend OUTPUT FILES (the primary interface)
# ---------------------------------------------------------------------------
def load_results(_version: float) -> Optional[dict]:
    """Load outputs/reports/results.json exactly as written by
    src/evaluate.py:write_report(). `_version` is only used as a cache key
    by the caller (typically os.path.getmtime of the file)."""
    if not os.path.exists(RESULTS_JSON_PATH):
        return None
    with open(RESULTS_JSON_PATH, "r") as f:
        return json.load(f)


def load_policy_comparison(_version: float) -> Optional[dict]:
    """Phase 2 report written by run_simulation.py (src/experiments.py)."""
    if not os.path.exists(POLICY_JSON_PATH):
        return None
    with open(POLICY_JSON_PATH, "r") as f:
        return json.load(f)


def load_timeseries(_version: float) -> Optional[pd.DataFrame]:
    """Load outputs/reports/simulation_timeseries.csv exactly as written by
    run_simulation.py (this is results.to_csv(...) from
    src/simulator.py:run_simulation())."""
    if not os.path.exists(TIMESERIES_CSV_PATH):
        return None
    df = pd.read_csv(TIMESERIES_CSV_PATH, parse_dates=["timestamp"])
    return df


def plots_available() -> dict:
    return {
        "scaling_comparison": SCALING_PLOT_PATH if os.path.exists(SCALING_PLOT_PATH) else None,
        "metric_comparison": METRIC_PLOT_PATH if os.path.exists(METRIC_PLOT_PATH) else None,
    }


# ---------------------------------------------------------------------------
# OPTIONAL live inference -- calls the EXISTING trained models directly.
# No training, no re-implemented math: WorkloadForecaster.predict() and
# AnomalyDetector.predict() are the same objects/methods run_simulation.py
# itself calls.
# ---------------------------------------------------------------------------
@dataclass
class LiveInference:
    available: bool
    reason: Optional[str] = None
    test_df: Optional[pd.DataFrame] = None
    pred_cpu: Optional["object"] = None
    pred_req: Optional["object"] = None
    anomaly_flags: Optional["object"] = None
    sla_threshold_ms: Optional[float] = None
    horizon_min: Optional[int] = None
    extra: dict = field(default_factory=dict)


def run_live_inference() -> LiveInference:
    """Rebuild the held-out test split with the backend's OWN
    preprocessing, then run the backend's OWN saved forecaster + anomaly
    detector on it. This does not touch train.py's training code path or
    any saved file -- it is a read-only forward pass, identical in spirit
    to what run_simulation.py does before calling the simulator.
    """
    try:
        from src import config
        from src.preprocessing import build_dataset
        from src.forecasting_model import WorkloadForecaster
        from src.anomaly_detector import AnomalyDetector
    except Exception as exc:
        return LiveInference(available=False, reason=f"{type(exc).__name__}: {exc}")

    try:
        forecaster = WorkloadForecaster.load()
        detector = AnomalyDetector.load()
    except Exception as exc:
        return LiveInference(
            available=False,
            reason=f"Could not load saved models from outputs/models/: {exc}",
        )

    try:
        _, _, test_df, _ = build_dataset()
        test_df = test_df.reset_index(drop=True)
        pred_cpu, pred_req = forecaster.predict(test_df)
        anomaly_flags = detector.predict(test_df)
    except Exception as exc:
        return LiveInference(available=False, reason=f"Inference failed: {exc}")

    return LiveInference(
        available=True,
        test_df=test_df,
        pred_cpu=pred_cpu,
        pred_req=pred_req,
        anomaly_flags=anomaly_flags,
        sla_threshold_ms=float(config.SLA_LATENCY_THRESHOLD_MS),
        horizon_min=int(config.HORIZON_STEPS),
    )


def expected_latency_ms(demand_rps: float, num_instances: int) -> Optional[float]:
    """Thin pass-through to the backend's own latency formula
    (src.sla_engine.expected_latency_ms) so the dashboard never
    re-implements the queueing approximation itself."""
    try:
        from src.sla_engine import expected_latency_ms as _fn
        return float(_fn(demand_rps, num_instances))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Re-running the existing backend entry points as subprocesses
# ---------------------------------------------------------------------------
@dataclass
class RunResult:
    ok: bool
    returncode: Optional[int]
    stdout: str
    stderr: str
    command: str


def _run_script(script_path: str, timeout: int) -> RunResult:
    cmd = [sys.executable, script_path]
    try:
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return RunResult(
            ok=proc.returncode == 0,
            returncode=proc.returncode,
            stdout=proc.stdout[-8000:],
            stderr=proc.stderr[-8000:],
            command=" ".join(cmd),
        )
    except subprocess.TimeoutExpired as exc:
        return RunResult(
            ok=False,
            returncode=None,
            stdout=(exc.stdout or "")[-8000:] if exc.stdout else "",
            stderr=f"Timed out after {timeout}s. This step can be slow on the "
                   f"first run.\n{(exc.stderr or '')[-4000:] if exc.stderr else ''}",
            command=" ".join(cmd),
        )
    except Exception as exc:  # pragma: no cover - defensive
        return RunResult(ok=False, returncode=None, stdout="", stderr=str(exc),
                          command=" ".join(cmd))


def run_simulation_script(timeout: int = 600) -> RunResult:
    """Runs `python run_simulation.py` exactly as documented in the
    backend's own README/run.py docstring. Loads the EXISTING saved
    models -- does not retrain anything. Regenerates
    outputs/reports/results.json, outputs/reports/simulation_timeseries.csv
    and outputs/plots/*.png."""
    return _run_script(SIMULATE_SCRIPT, timeout=timeout)


def retrain_script(timeout: int = 1200) -> RunResult:
    """Runs `python train.py` exactly as documented in the backend's own
    docstring. WARNING (surfaced in the UI, not hidden here): this
    overwrites outputs/models/*.joblib with newly trained models."""
    return _run_script(TRAIN_SCRIPT, timeout=timeout)
