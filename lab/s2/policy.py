"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Queue- and cold-start-aware autoscaling policy."""
    cap = max(1e-6, obs.capacity)
    prev_t = mem.get("prev_t")
    prev_waiting = mem.get("prev_waiting", 0)

    if prev_t is None:
        lam_inst = float(obs.running + obs.waiting)
    else:
        dt = max(1.0, obs.t - prev_t)
        if obs.waiting > 0:
            lam_inst = max(0.0, obs.ready * cap + (obs.waiting - prev_waiting) / dt)
        else:
            lam_inst = float(obs.running)

    prev_ewma = mem.get("lam_ewma", lam_inst)
    alpha = 0.60 if lam_inst >= prev_ewma else 0.35
    lam_ewma = alpha * lam_inst + (1.0 - alpha) * prev_ewma

    # Track positive arrival slope so long cold starts pre-warm during traffic ramps
    prev_lam = mem.get("prev_lam", lam_ewma)
    slope = max(0.0, (lam_ewma - prev_lam) / max(1.0, obs.t - prev_t)) if prev_t is not None else 0.0

    mem["prev_t"] = obs.t
    mem["prev_waiting"] = obs.waiting
    mem["lam_ewma"] = lam_ewma
    mem["prev_lam"] = lam_ewma

    # Estimate effective backlog after crediting workers already starting
    credit = obs.starting * cap * max(float(DECIDE_EVERY), 0.5 * obs.cold_s)
    eff_waiting = max(0.0, obs.waiting - credit)

    lam_proj = max(lam_inst, lam_ewma) if obs.waiting > 0 else lam_ewma
    lookahead_s = min(15.0, 0.3 * obs.cold_s)
    lam_target = lam_proj + slope * lookahead_s
    drain_s = max(float(DECIDE_EVERY), 2.0 + 0.25 * obs.cold_s)

    desired_raw = max(MIN_WORKERS, math.ceil((lam_target * 1.10 + eff_waiting / drain_s) / cap))

    # Stabilization window prevents thrashing and re-paying cold start
    window = max(15.0, min(35.0, 10.0 + 0.5 * obs.cold_s))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired_raw))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]

    current = obs.ready + obs.starting
    if desired_raw < current:
        desired = max(d for _, d in hist)
        if obs.waiting > 0:
            desired = max(desired, obs.ready)
        return desired
    return desired_raw


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
