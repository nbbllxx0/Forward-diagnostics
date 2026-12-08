"""Development target draws and the two common starts."""
from dataclasses import dataclass

import numpy as np

from .geometry import BOUNDS, family, geometry_ok
from .packet import residual, maximum
from .controller import coordinates, design


@dataclass(frozen=True)
class Label:
    geometry: tuple
    response: tuple


def draws(task, generator, split):
    lo, hi = BOUNDS[task]
    while True:
        geometry = generator.uniform(lo, hi).tolist()
        yield geometry, family(task, geometry) == split and geometry_ok(task, geometry)


def starts(task, target, bank, first):
    if not bank:
        raise ValueError("At least one converged development label is required.")
    distances = [maximum(task, residual(task, item.response, target)) for item in bank]
    pick = bank[int(np.argmin(distances))]
    responses = np.array([label.response for label in bank])
    mean, scale = responses.mean(axis=0), np.maximum(responses.std(axis=0), 1e-3)
    features = (responses - mean) / scale
    normalized = np.vstack([coordinates(task, label.geometry) for label in bank])
    baseline = normalized.mean(axis=0)
    penalty = 0.15 * np.eye(len(bank))
    coeff = np.linalg.solve(features @ features.T + penalty, normalized - baseline)
    predicted = baseline + ((target - mean) / scale) @ features.T @ coeff
    predicted = design(task, np.clip(predicted, 0, 1))
    if not geometry_ok(task, predicted):
        # Use the feasible bank mean as the inverse fit's deterministic projection anchor.
        anchor = np.asarray(pick.geometry)
        predicted = np.asarray(predicted)
        for ratio in np.geomspace(0.5, 1/1024, 10):
            q = (anchor + ratio * (predicted - anchor)).tolist()
            if geometry_ok(task, q):
                predicted = q
                break
        else:
            predicted = list(anchor)
    bundle = [("catalogue", list(pick.geometry)), ("inverse_fit", predicted)]
    return bundle if first == "catalogue" else bundle[::-1]
