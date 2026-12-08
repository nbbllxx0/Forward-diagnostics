"""Fit a small action selector to already metered development trajectories."""
from collections import Counter
from dataclasses import asdict

import numpy as np

from .controller import best_candidate, numerical_policy
from .geometry import TASKS
from .packet import ACTIONS, ACTION_RESULT, maximum


def features(task, index, signed, action):
    errors = [maximum(task, np.array(row)) for row in signed.values()]
    best = min(errors, default=10.)
    state = np.array([1., float(index == 2), min(best, 10.) / 10., float(not errors),
                      float("g1" in signed), *(float(t == task) for t in TASKS)])
    return np.outer([float(name == action) for name in ACTIONS], state).ravel()


def fit(decisions, handoffs, replays, excluded):
    outcomes = {(r["target_id"], r["arm"], r["checkpoint"]): r["status"] == "verified_pass"
                for r in (*handoffs, *replays)}
    traces = [r for r in decisions if r["target_id"] not in excluded and r["choice"] is not None]
    x = np.array([features(r["task"], r["decision_index"], r["shared_residual"], r["choice"]["action"])
                  for r in traces])
    y = np.array([outcomes[r["target_id"], r["arm"], r["decision_index"]] for r in traces], dtype=float)
    groups = np.array([r["target_id"] for r in traces])

    def coefficients(active, penalty):
        xx = x[active]
        return np.linalg.solve(xx.T @ xx + penalty * np.eye(x.shape[1]), xx.T @ y[active])

    folds = sorted(set(groups))
    errors = {}
    for penalty in (.1, 1., 10.):
        errors[penalty] = float(np.mean([
            np.mean((x[groups == target] @ coefficients(groups != target, penalty) - y[groups == target])**2)
            for target in folds]))
    penalty = min(errors, key=lambda p: (errors[p], p))
    return {"coefficients": coefficients(np.ones(len(x), dtype=bool), penalty).tolist(),
            "penalty": penalty, "target_fold_squared_errors": {str(p): e for p, e in errors.items()},
            "training_targets": folds, "training_decisions": len(traces),
            "observed_actions": dict(Counter(r["choice"]["action"] for r in traces))}


def policy(artifact, settings):
    def select(packet):
        view, task, target = packet["observations"], packet["task"], packet["target"]
        available = {key: {"response": value, "converged": view["convergence"][key],
                           "operable": view["admissibility"][key]} for key, value in view["forward"].items()}
        last = {**view["agreement"], "probes": view.get("probes")} if "agreement" in view else None
        index = packet["decision_index"]
        baseline = numerical_policy(task, target, available, "g1" in available, last, settings, index)
        candidate = best_candidate(task, target, available)
        if candidate is None:
            return asdict(baseline)
        def score(action):
            return float(features(task, index, view["residual"], action) @ artifact["coefficients"])
        action = max(ACTIONS, key=lambda a: (score(a), a == baseline.action))
        return {"action": action, "nominate": candidate if action == "stop" else ACTION_RESULT,
                "evidence": "residual"}
    return select
