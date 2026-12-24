"""
SLA evaluation logic: a lightweight M/M/1-style queueing approximation that
turns (demand, capacity) into an expected response latency, plus the two
scaling policies compared by run_simulation.py:

  - ReactivePolicy: classic "scale up when observed CPU > threshold"
    autoscaler (the existing/baseline approach from the review deck).
  - ProactivePolicy: the proposed contribution -- forecast future load,
    filter the forecast trigger through the anomaly detector, and scale
    BEFORE the predicted SLA breach actually arrives. It also keeps a
    reactive safety-net trigger (see that class's docstring for why: a
    truly unpredictable, no-precursor burst cannot be forecast by ANY
    model, predictive or not -- this was found empirically while building
    this project, not assumed up front; see README "Honesty notes").

Latency model:
    rho = demand_rps / (num_instances * capacity_per_instance_rps)
    latency_ms = BASE_LATENCY_MS / max(1 - rho, epsilon)   [rho < 1]
    latency_ms = (BASE_LATENCY_MS / 0.001) * (1 + 8 * (rho - 0.999))   [rho >= 0.999, saturated/backlog]

This is a standard, textbook approximation (latency blowing up as utilisation
approaches capacity) -- it is NOT a measured latency curve from a real
system, and that should be stated plainly if asked. It is sufficient to
produce the qualitative behaviour the project needs to demonstrate: reactive
scaling arrives too late and eats an SLA-violation window, proactive scaling
arrives before the breach.
"""

from src import config


def expected_latency_ms(demand_rps, num_instances,
                         capacity_per_instance=config.CAPACITY_PER_INSTANCE_RPS,
                         base_latency=config.BASE_LATENCY_MS):
    capacity = max(num_instances, 1) * capacity_per_instance
    rho = demand_rps / capacity
    # Continuous and non-decreasing in rho. (Phase 1 used base*(1+8*(rho-1))
    # for rho >= 1, which DROPPED latency back to ~base at saturation and
    # under-counted overloaded minutes; it did not affect the Phase 1 saved
    # results because no simulated minute had rho >= 1.)
    rho_sat = 0.999
    if rho < rho_sat:
        return base_latency / (1 - rho)
    return base_latency / (1 - rho_sat) * (1 + 8 * (rho - rho_sat))


class _BasePolicy:
    """Shared bookkeeping: current instance count + a queue of pending
    (not-yet-active) provisioning requests, each with an ETA."""

    name = "base"

    def __init__(self):
        self.instances = config.MIN_INSTANCES
        self.pending = []          # list of [ready_at_minute, delta]
        self.ops = []              # requested scaling operations: (t, delta, trigger)

    def _activate_ready(self, t):
        still_pending = []
        for ready_at, delta in self.pending:
            if ready_at <= t:
                self.instances = int(
                    min(config.MAX_INSTANCES,
                        max(config.MIN_INSTANCES, self.instances + delta))
                )
            else:
                still_pending.append([ready_at, delta])
        self.pending = still_pending

    def pending_total(self):
        """Net instances already requested but not yet active."""
        return sum(d for _, d in self.pending)

    def pending_up(self):
        return sum(d for _, d in self.pending if d > 0)

    def effective_instances(self):
        """Active + already-requested capacity, clamped to limits."""
        return int(min(config.MAX_INSTANCES,
                       max(config.MIN_INSTANCES, self.instances + self.pending_total())))

    def _request_scale(self, t, delta, trigger="reactive",
                       delay=config.PROVISIONING_DELAY_MIN):
        self.ops.append((t, delta, trigger))
        self.pending.append([t + delay, delta])
        self.last_scale_up = t if delta > 0 else self.last_scale_up
        self.last_scale_down = t if delta < 0 else self.last_scale_down

    def in_cooldown(self, t, last, cooldown):
        return (t - last) < cooldown


class ReactivePolicy(_BasePolicy):
    """Scales purely on the CURRENT observed CPU reading."""

    name = "reactive"

    def __init__(self):
        super().__init__()
        self.last_scale_up = -10_000
        self.last_scale_down = -10_000

    def step(self, t, observed_cpu, **_):
        self._activate_ready(t)
        if observed_cpu > config.REACTIVE_SCALE_UP_CPU:
            if not self.in_cooldown(t, self.last_scale_up, config.REACTIVE_SCALE_UP_COOLDOWN_MIN):
                self._request_scale(t, +1)
        elif observed_cpu < config.REACTIVE_SCALE_DOWN_CPU and self.instances > config.MIN_INSTANCES:
            if not self.in_cooldown(t, self.last_scale_down, config.REACTIVE_SCALE_DOWN_COOLDOWN_MIN):
                self._request_scale(t, -1)


class HybridPolicy(_BasePolicy):
    """Predictive-primary, reactive-fallback hybrid.

    Primary path: scale on the FORECAST load HORIZON_STEPS ahead, filtered
    through the anomaly detector so a transient spike/DDoS-shaped point
    doesn't trigger wasteful over-provisioning (review deck objective 2).
    This is what lets it get ahead of PREDICTABLE load growth (the daily
    ramp into peak hours, which is visible in recent trend + time-of-day
    features well before it becomes a breach) -- something a purely
    reactive system cannot do by construction.

    Fallback path: a reactive trigger on the CURRENT observed reading,
    same threshold and cooldown as the baseline. This exists because a
    workload can also contain sudden, no-precursor bursts (a flash crowd
    that starts at an arbitrary minute with nothing in the preceding hour
    to hint at it) -- and no forecasting model, LSTM or otherwise, can
    predict a genuinely unpredictable event from history alone. Without
    this fallback, the "proactive" system would silently do WORSE than
    the reactive baseline on exactly these bursts, because it would be
    waiting on a forecast that structurally cannot fire in time. The
    fallback guarantees the proposed system is never slower to react than
    the baseline, while the predictive path is what gives it an edge on
    the load pattern that IS learnable.

    The anomaly gate applies ONLY to the predictive (forecast-triggered)
    path, not to the reactive fallback. The filter's job is to stop the
    system pre-provisioning AHEAD of a possible attack it hasn't confirmed
    yet ("unnecessary scaling" in the review deck's own wording); it is
    deliberately not used to withhold capacity once the system is ALREADY
    breaching SLA right now, regardless of cause -- real deployments
    handle confirmed attack traffic by rate-limiting/blocking it at the
    edge (a WAF), not by leaving paying users latency-starved during it.
    This also means the proposed system is, by construction, never worse
    than the reactive baseline's current-moment responsiveness -- only
    ever earlier, via the predictive path.

    PHASE 2: configurable so the same class covers the predictive-only
    policy and every ablation variant:
      use_predictive         forecast-driven scale-up / scale-down path
      use_reactive_fallback  ungated "observed CPU > threshold" scale-up
      use_anomaly_gate       suppress the predictive path on flagged minutes
      pending_aware          judge the forecast against ACTIVE + PENDING
                             capacity (instead of active only) and never
                             request capacity beyond MAX_INSTANCES; also do
                             not shed capacity while a scale-up is pending.
    The reactive fallback is deliberately NOT suppressed by pending capacity
    (only by cooldown and the MAX limit), so it is never weaker than the
    baseline's trigger."""

    def __init__(self, use_predictive=True, use_reactive_fallback=True,
                 use_anomaly_gate=True, pending_aware=None, name="proactive"):
        super().__init__()
        self.name = name
        self.use_predictive = use_predictive
        self.use_reactive_fallback = use_reactive_fallback
        self.use_anomaly_gate = use_anomaly_gate
        self.pending_aware = (config.PENDING_AWARE_SCALING
                              if pending_aware is None else pending_aware)
        self.last_scale_up = -10_000
        self.last_scale_down = -10_000

    def step(self, t, observed_cpu, predicted_req_rps=None,
             is_anomalous=False, **_):
        self._activate_ready(t)

        reactive_trigger = (self.use_reactive_fallback
                            and observed_cpu > config.REACTIVE_SCALE_UP_CPU)

        gated = self.use_anomaly_gate and is_anomalous
        capacity_now = self.effective_instances() if self.pending_aware else self.instances
        predictive_trigger = False
        predicted_latency = None
        if self.use_predictive and predicted_req_rps is not None and not gated:
            predicted_latency = expected_latency_ms(predicted_req_rps, capacity_now)
            predictive_trigger = predicted_latency > config.SLA_LATENCY_THRESHOLD_MS

        if reactive_trigger or predictive_trigger:
            at_limit = self.pending_aware and capacity_now >= config.MAX_INSTANCES
            if (not at_limit and not self.in_cooldown(
                    t, self.last_scale_up, config.PROACTIVE_SCALE_UP_COOLDOWN_MIN)):
                self._request_scale(t, +1,
                                    "reactive" if reactive_trigger else "predictive")
            return

        # Scale-down follows only the (gated) predictive signal.
        if predicted_latency is None:
            return
        can_shed = capacity_now > config.MIN_INSTANCES
        if self.pending_aware:
            can_shed = can_shed and self.pending_up() == 0
        if (predicted_latency < config.SLA_LATENCY_THRESHOLD_MS * config.PROACTIVE_SCALE_DOWN_SLACK
                and can_shed
                and not self.in_cooldown(t, self.last_scale_down,
                                         config.PROACTIVE_SCALE_DOWN_COOLDOWN_MIN)):
            self._request_scale(t, -1, "predictive")


class ProactivePolicy(HybridPolicy):
    """Default hybrid policy (kept under its Phase 1 name for compatibility)."""
