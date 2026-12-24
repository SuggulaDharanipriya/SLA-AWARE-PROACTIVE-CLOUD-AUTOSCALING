"""
Central configuration for the SLA-Aware Proactive Cloud Autoscaler.

Every "assumption" number in this file (SLA threshold, provisioning delay,
cost figures, capacity-per-instance) is clearly labelled. They are realistic
illustrative values used because this project runs on synthetic workload
traces, not a live cloud account -- see README.md "Honesty / defensibility
notes" for why, and what you'd change to move to a real trace.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUTPUTS_DIR = os.path.join(ROOT_DIR, "outputs")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
PLOTS_DIR = os.path.join(OUTPUTS_DIR, "plots")
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")

RAW_DATA_PATH = os.path.join(DATA_DIR, "workload_trace.csv")

# ---------------------------------------------------------------------------
# Time-series generation / windowing
# ---------------------------------------------------------------------------
RESOLUTION_MINUTES = 1          # one sample per simulated minute
TOTAL_DAYS = 15                 # total synthetic trace length
TRAIN_DAYS = 10
VAL_DAYS = 2
TEST_DAYS = 3

LOOKBACK_STEPS = 60              # 60 minutes of history used as features
HORIZON_STEPS = 15               # forecast 15 minutes ahead (matches the
                                  # "10-15 min ahead" objective in the review deck)

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# SLA / infrastructure model
# ---------------------------------------------------------------------------
# Per-instance serving capacity, in requests/sec, before queueing delay
# dominates. This is an assumption calibrated so that the synthetic workload
# produces a realistic mix of comfortable, tight, and breached periods --
# not a measured figure.
CAPACITY_PER_INSTANCE_RPS = 20.0

BASE_LATENCY_MS = 40.0           # latency floor with an idle server
SLA_LATENCY_THRESHOLD_MS = 200.0  # matches T_max in the review deck (slide 6)

MIN_INSTANCES = 3
MAX_INSTANCES = 40

# Reactive baseline: classic "CPU > threshold" autoscaler.
# Cooldowns are asymmetric (scale up fast, scale down slowly) -- this is
# standard real-autoscaler practice (e.g. Kubernetes HPA defaults behave
# the same way) and applied identically to both policies below so the
# comparison stays fair.
REACTIVE_SCALE_UP_CPU = 80.0     # %, matches the review deck's ">80%" example
REACTIVE_SCALE_DOWN_CPU = 35.0
REACTIVE_SCALE_UP_COOLDOWN_MIN = 3
REACTIVE_SCALE_DOWN_COOLDOWN_MIN = 15

# Provisioning lag: time between a scaling decision and the new instance
# becoming able to serve traffic. The review deck cites 3-5 minutes for VM
# spin-up; we use the lower bound as a slightly optimistic reactive baseline
# so the comparison isn't stacked in the proposed system's favour.
PROVISIONING_DELAY_MIN = 3

# Proactive engine (same asymmetric-cooldown idea as the reactive baseline)
PROACTIVE_SCALE_UP_COOLDOWN_MIN = 3
PROACTIVE_SCALE_DOWN_COOLDOWN_MIN = 15
# How much slack (as a fraction of the SLA threshold) to keep before
# shedding an instance. Lower = leaner/cheaper but less safety margin
# ahead of the next burst; higher = more conservative. This is the main
# knob for the cost vs SLA-violation trade-off (see README "Trade-off
# analysis" / review deck objective 4).
PROACTIVE_SCALE_DOWN_SLACK = 0.25
ANOMALY_CONTAMINATION = 0.004    # expected fraction of anomalous minutes

# ---------------------------------------------------------------------------
# Illustrative cost model (NOT real cloud pricing -- for the trade-off
# analysis / "expected outcomes" chart only; state this if asked in viva)
# ---------------------------------------------------------------------------
COST_PER_INSTANCE_MINUTE_USD = 0.0017   # ~ $0.10/hr small-VM ballpark
SLA_PENALTY_PER_VIOLATION_MINUTE_USD = 0.50

# ---------------------------------------------------------------------------
# Phase 2 additions
# ---------------------------------------------------------------------------
# Hybrid/proactive policy counts instances already being provisioned
# ("pending") when judging forecast load and when deciding to add/shed
# capacity. Set False to reproduce the Phase 1 (legacy) behaviour.
PENDING_AWARE_SCALING = True

# Metric definition only (not a tuned parameter): a scale-up followed by a
# scale-down (or vice versa) within this many minutes counts as one
# oscillation.
OSCILLATION_WINDOW_MIN = 30
