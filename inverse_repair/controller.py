"""The common bounded repair operations and the numerical decision policy."""
import numpy as np
from scipy.optimize import lsq_linear

from .geometry import BOUNDS
from .packet import ACTION_RESULT, Decision, maximum, residual


def coordinates(task, design):
    lo, hi = map(np.asarray, BOUNDS[task])
    return (np.asarray(design) - lo) / (hi - lo)


def design(task, z):
    lo, hi = map(np.asarray, BOUNDS[task])
    return np.clip(lo + z * (hi - lo), lo, hi).tolist()


def objective(task, result, target):
    if not result.get("converged") or result.get("response") is None:
        return None
    return residual(task, result["response"], target, objective=True)


def best_candidate(task, target, observations):
    eligible = [(candidate_id, evaluation) for candidate_id, evaluation in observations.items()
                if evaluation.get("converged") and evaluation.get("operable", True)
                and evaluation.get("response") is not None]
    return min(eligible, key=lambda item: maximum(task, residual(task, item[1]["response"], target)),
               default=(None, None))[0]


def finite_difference(task, target, geometry, base, evaluate, fraction):
    z = coordinates(task, geometry)
    r = objective(task, base, target)
    columns, probes = [], []
    for i in range(len(z)):
        sign = 1. if z[i] + fraction <= 1 else -1.
        h = sign * fraction
        q = z.copy()
        q[i] += h
        trial = evaluate(design(task, q), "probe")
        value = objective(task, trial, target)
        columns.append((value - r) / h if r is not None and value is not None else None)
        probes.append({"coordinate": i, "normalized_step": h,
                       "scaled_derivative": None if columns[-1] is None else columns[-1].tolist()})
    jac = np.column_stack(columns) if all(col is not None for col in columns) else None
    return jac, probes


def local(task, target, geometry, base, evaluate, settings, radius, previous=None,
          calibration=False):
    state = {"agreement": None, "probes": [], "jacobian": None, "condition": None, "accepted": False}
    z = coordinates(task, geometry)
    r = objective(task, base, target)
    jac = None
    if previous is not None and previous.get("accepted") and previous.get("jacobian") is not None:
        jac = previous["jacobian"]
    if jac is None or calibration:
        jac, state["probes"] = finite_difference(task, target, geometry, base, evaluate, settings["probe_fraction"])
    if jac is None:
        if calibration:
            evaluate(geometry, "trial")
        return state, None
    singular = np.linalg.svd(jac, compute_uv=False)
    state["condition"] = float(singular[0] / max(singular[-1], 1e-15))
    augmented = np.vstack((jac, np.sqrt(settings["regularization"]) * np.eye(len(z))))
    rhs = np.r_[-r, np.zeros(len(z))]
    step = lsq_linear(augmented, rhs, bounds=(np.maximum(-z, -radius), np.minimum(1-z, radius))).x
    proposed = design(task, z + step)
    trial = evaluate(proposed, "trial")
    new = objective(task, trial, target)
    predicted = float(r @ r - (r + jac @ step) @ (r + jac @ step))
    if new is not None and predicted > 1e-12:
        state["agreement"] = float((r @ r - new @ new) / predicted)
        state["accepted"] = state["agreement"] >= settings["minimum_agreement"] and trial.get("operable", True)
        if state["accepted"]:
            jac = jac + np.outer(new - r - jac @ step, step) / max(step @ step, 1e-15)
    state["jacobian"] = jac
    return state, proposed


def derivative_free(task, target, geometry, evaluate, radius):
    z = coordinates(task, geometry)
    for i in range(len(z)):
        q = z.copy()
        q[i] += radius if q[i] <= 0.5 else -radius
        evaluate(design(task, q), "trial")


def numerical_policy(task, target, observations, alternate_used, previous, settings, index):
    candidate = best_candidate(task, target, observations)
    value = observations.get(candidate)
    if value is not None and maximum(task, residual(task, value["response"], target)) <= settings["stop_residual"]:
        return Decision("stop", candidate, "residual")
    if value is None:
        return Decision("restart" if not alternate_used else "repair_derivative_free", ACTION_RESULT, "convergence")
    if previous and previous.get("probes") and (previous.get("condition") is None
       or previous["condition"] > settings["maximum_condition"]):
        return Decision("repair_derivative_free", ACTION_RESULT, "probes")
    if previous and not previous.get("accepted") and not alternate_used:
        return Decision("restart", ACTION_RESULT, "agreement")
    if previous and previous.get("agreement") is not None:
        radius = "repair_large" if previous["agreement"] >= settings["good_agreement"] else "repair_small"
        return Decision(radius, ACTION_RESULT, "agreement")
    return Decision("repair_medium", ACTION_RESULT, "residual")
