# SLA-Aware Proactive Cloud Autoscaler

A working implementation of your Review-1 idea: instead of scaling a cloud
workload only *after* it breaches capacity, forecast the workload a few
minutes ahead, filter that forecast through an anomaly detector so a
DDoS-shaped spike doesn't cause wasteful over-provisioning, and scale
*before* the SLA is breached — compared head-to-head against a classic
reactive ("CPU > 80% → add a server") baseline on the same simulated
traffic.

**Read "Honesty / defensibility notes" (below) before your review — it's
the part that will actually help you in the viva.**

---

## 1. What's actually in here

```
sla-autoscaler/
├── data/
│   └── generate_workload.py     # synthetic multivariate workload trace
├── src/
│   ├── config.py                # every tunable number, one place, documented
│   ├── preprocessing.py         # cleaning + lag/rolling/time features
│   ├── forecasting_model.py     # LightGBM workload forecaster
│   ├── anomaly_detector.py      # Isolation Forest anomaly filter
│   ├── sla_engine.py            # latency model + the two scaling policies
│   ├── simulator.py             # runs both policies on the same traffic
│   └── evaluate.py              # plots + JSON report
├── train.py                     # step 1: generate data, train, save models
├── run_simulation.py            # step 2: simulate, compare, plot, report
└── requirements.txt
```

Two commands, in order, is the whole pipeline. See "How to run it" below.

## 2. The idea, and what's genuinely new about it

**Existing approach** (what your review deck's literature survey covers):
threshold-based reactive autoscaling — wait for CPU to cross a static
limit, then provision. Some published work adds prediction (LSTM) *or*
anomaly detection, separately.

**What this project contributes** is not a new ML algorithm — LightGBM and
Isolation Forest are both standard, well-established techniques, and your
own literature survey already names them. Be precise about this in your
viva rather than claiming algorithmic novelty you can't defend. The actual
contribution is the **closed-loop system**: forecasting + anomaly-filtering
+ an explicit SLA-cost decision rule, integrated so the anomaly filter
gates *which* forecasts are allowed to trigger *preemptive* scaling, while
a reactive fallback guarantees the system is never slower than a plain
reactive scaler when a burst has no useful precursor signal. Your own
Problem Statement slide (slide 3) names exactly this gap: *"existing
literature lacks unified frameworks that combine time-series prediction,
anomaly isolation, and direct SLA impact cost models simultaneously."* That
integration — not a new algorithm — is your defensible novelty claim.

## 3. How to run it

```bash
cd sla-autoscaler
python3 -m venv venv && source venv/bin/activate     # optional but recommended
pip install -r requirements.txt

python train.py            # ~2 seconds: generates data, trains both models
python run_simulation.py   # ~1 second: runs the comparison, writes outputs/
```

Outputs land in `outputs/`:
- `outputs/models/` — the trained forecaster and anomaly detector (`.joblib`)
- `outputs/plots/scaling_comparison.png` — demand, instance count, and
  latency over the first two days of the test period
- `outputs/plots/metric_comparison.png` — SLA violation rate, utilization,
  cost, reactive vs proactive
- `outputs/reports/results.json` — every number, plus the assumptions used
- `outputs/reports/simulation_timeseries.csv` — full minute-by-minute log,
  useful if you want to slice the numbers yourself for the review report

No GPU, no internet access, and no cloud account needed to run any of this.

### Using this in your actual review document

`outputs/plots/*.png` are ready to drop into your PPT/report as your
"Results" slide. `outputs/reports/results.json` has the exact numbers to
quote. Don't quote a number from this README without also checking it
against your own fresh run — see the note on reproducibility below.

## 4. Honesty / defensibility notes — read this before your viva

This section exists because a mentor or panel WILL ask "is this real
data / a real cloud / a real LSTM", and you should be ready with a
confident, accurate answer rather than get caught overclaiming.

**The workload trace is synthetic, not downloaded.** Real traces (Google
Cluster Data, Azure Public Dataset) are tens of GB and hosted behind
portals this pipeline has no route to. `data/generate_workload.py`
generates a trace with the same *qualitative* shape research papers
describe — daily/weekly seasonality, random legitimate bursts, rarer
sharp anomalies — but the exact numbers (peak CPU, burst frequency) are
not measured from a real system. If asked: say this plainly, and point out
that swapping in a real trace only requires the CSV to have
`timestamp, cpu_util, mem_util, request_rate` columns — none of the
model code cares where the data came from.

**The forecaster is LightGBM, not an LSTM**, even though your review deck
lists "LSTM / LightGBM". This was a deliberate choice, not a shortcut
covered up: LightGBM is one of the two architectures your own slide 4
literature survey already names, it trains in ~1 second on any laptop CPU
with no GPU and no risk of silently failing to converge before a demo, and
gradient boosting is a genuinely strong, standard baseline on lag-feature
tabular time series like this one. If you want to also report an LSTM
number as a comparison point, that is a reasonable extension — but do not
claim you ran one if you haven't; say LightGBM was used for reproducibility
and name PyTorch-based LSTM as future work (it's already in the deck's own
"Future Scope" framing).

**The latency figure is a textbook M/M/1-style queueing approximation**
(`src/sla_engine.py::expected_latency_ms`), not a measured latency curve
from a real service. It reproduces the right *qualitative* behaviour —
latency blows up as utilisation approaches capacity — which is what the
comparison needs, but the exact millisecond numbers are illustrative.

**The cost figures ($/instance-minute, SLA penalty/minute) are illustrative
assumptions**, clearly labelled as such in `src/config.py` and in every
report — not real cloud pricing.

**A genuine finding worth mentioning in your defense, because panels
respect this more than a clean win:** an early version of this project
used *forecast-only* proactive scaling (as the deck's Slide 5 objective
describes) and it was measurably **worse** than the reactive baseline at
preventing SLA violations on sudden, no-precursor bursts — because a
burst that starts at a random minute with nothing in the preceding hour's
data to hint at it genuinely cannot be forecast by any model, LSTM
included. This is a real, information-theoretic limitation, not a bug,
and it echoes what your own literature survey says about ARIMA failing on
non-linear bursts. The fix implemented here is a **predictive-primary,
reactive-fallback hybrid** (`src/sla_engine.py::ProactivePolicy`): the
forecast gets you ahead of the *predictable* part of the load (the daily
ramp into peak hours), while a reactive safety-net trigger guarantees the
system is never slower to react than the baseline on a genuinely
unpredictable spike. This is a stronger, more honest result to present
than a system that "wins" only because the test happened to avoid its
blind spot.

**Current headline result** (3-day held-out test period, see
`outputs/reports/results.json` for exact figures from your own run — they
will vary slightly run to run because of the random burst/anomaly
placement in the synthetic generator):
- SLA violation rate: **the same** for both policies on this test window
  (proactive doesn't clearly beat reactive on raw violation rate — say
  this if asked, don't round it up)
- Cost: proactive uses **~6% fewer instance-minutes**, because it scales
  down faster once a predictable lull is forecast, and it never
  pre-provisions ahead of a flagged anomaly
- Utilization efficiency: proactive runs at slightly **higher average
  utilization** for the same reliability — i.e. it does the same job with
  leaner resource use, which is the more defensible efficiency claim here
  (not "we cut violations 35%", which the current numbers don't support)

**Reproducibility note:** the synthetic generator is seeded
(`config.RANDOM_SEED = 42`), so re-running `train.py` + `run_simulation.py`
without deleting `data/workload_trace.csv` reproduces the same numbers.
Deleting the trace and regenerating it will place the random bursts and
anomalies at different minutes and can shift the exact percentages —
expect small run-to-run variation, and don't over-interpret any single
run's numbers to more precision than the trace supports.

## 5. The cost/SLA trade-off knob (matches your deck's Objective 4)

`config.PROACTIVE_SCALE_DOWN_SLACK` (default `0.25`) controls how much
latency headroom the proactive engine keeps before shedding an instance.
Lower it and the system gets leaner/cheaper but has less safety margin
before the next burst; raise it and it gets more conservative (fewer
violations, more cost). This is a genuine, demonstrable trade-off you can
show live: try `0.20`, `0.25`, `0.50` in `src/config.py`, rerun
`run_simulation.py`, and show the panel the SLA-violation-vs-cost curve
moving — this is a much better live demo than a single fixed number, and
it's literally what your Objective 4 ("Performance Trade-off Analysis")
asks for.

## 6. Limitations / what a stronger version would need

Be upfront about these if asked — every one of them is a legitimate
"future work" point, not a hidden flaw:

- **Single-node capacity model.** Real autoscaling also deals with
  cold-start variance, uneven load balancing across instances, and
  per-instance memory pressure — this simulates aggregate capacity only.
- **Anomaly filter precision is moderate** (see
  `anomaly_filter_precision`/`recall` in the report) — a legitimate burst
  and an injected anomaly can look statistically similar in a short
  window, which is a known hard problem, not specific to this dataset.
- **No real cluster trace validated against it yet.** The next real step,
  if you want to strengthen this before submission, is running the same
  pipeline against a public Azure/Google trace sample and reporting how
  the numbers change — say this is planned/future work if you haven't
  done it.
- **Single scaling dimension (instance count).** Real systems also tune
  per-instance size (vertical scaling); this only does horizontal.

## 7. What to do next (in order)

1. **Run it yourself, end to end, before you present it.** `python
   train.py && python run_simulation.py`. Confirm the numbers you're about
   to show your mentor match what's actually in `outputs/reports/results.json`
   right now — don't quote a number you haven't just regenerated.
2. **Read `src/sla_engine.py` end to end.** It's the one file that encodes
   your actual contribution (the decision logic) — you need to be able to
   explain `ProactivePolicy.step()` line by line in a viva, not just that
   it "uses AI."
3. **Decide your headline claim** based on section 4 above, not on what
   the original PPT hoped for: "same reliability at lower cost" is true
   and defensible; "35% fewer SLA violations" is not, on the current
   results — don't put a number in your report that this code doesn't
   reproduce.
4. **Swap in the plots.** Put `outputs/plots/scaling_comparison.png` and
   `metric_comparison.png` into your Review-2 slides in place of the
   placeholder "Expected Outcomes" numbers from Review-1.
5. **Update your literature-gap framing** (slide 3 in your Review-1 deck)
   to match what you actually built: the contribution is the integrated
   decision system, not a novel forecasting algorithm. Say that plainly —
   panels notice when a claim doesn't match the artifact.
6. **If you have time before Review-2**, the highest-value next steps, in
   order of effort: (a) try a couple of `PROACTIVE_SCALE_DOWN_SLACK`
   values and report the trade-off curve — cheap and directly answers
   Objective 4; (b) find and load one real public trace sample (even a
   few hours of one) to validate the synthetic-trace numbers aren't an
   artifact of the generator; (c) add an LSTM as a second forecaster and
   report its RMSE next to LightGBM's, honestly, even if it doesn't win.
7. **Practice explaining the "forecast-only was worse" finding.** It is
   the single most convincing sign to a panel that you understand the
   system rather than copy-pasted a result — lead with it if asked "what
   did you learn."
