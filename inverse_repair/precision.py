"""Registered conservative simultaneous interval and exact planning power."""
from functools import lru_cache

import numpy as np
from scipy.special import xlogy
from scipy.stats import binom

TAIL = 0.05 / 12


@lru_cache(maxsize=128)
def bernoulli_bounds(n):
    k = np.arange(n + 1)
    p = k / n
    cutoff = -np.log(TAIL) / n

    def search(lower):
        low, high = (np.zeros_like(p), p.copy()) if lower else (p.copy(), np.ones_like(p))
        for _ in range(56):
            guess = (low + high) / 2
            with np.errstate(divide="ignore", invalid="ignore"):
                kl = xlogy(p, p) + xlogy(1-p, 1-p) - xlogy(p, guess) - xlogy(1-p, 1-guess)
            move_up = (kl > cutoff) if lower else (kl <= cutoff)
            low = np.where(move_up, guess, low)
            high = np.where(move_up, high, guess)
        return (low + high) / 2

    return search(True), search(False)


def paired(wins, losses, n):
    low, up = bernoulli_bounds(n)
    return [(wins - losses) / n, float(low[wins] - up[losses]), float(up[wins] - low[losses])]


def power(n, win, loss, margin):
    lower, upper = bernoulli_bounds(n)
    threshold = np.searchsorted(lower, upper + margin, side="right" if margin == 0 else "left")
    losses = np.arange(n + 1)
    win_probability_given_no_loss = win / (1 - loss)
    return float(binom.pmf(losses, n, loss) @ binom.sf(threshold-1, n-losses, win_probability_given_no_loss))


def precision_forecast(margin):
    scenarios = {"diagnostic_primary": (.15, .05, 0), "diagnostic_sensitivity": (.20, .10, 0),
                 "incumbent_primary": (.25, .05, margin), "incumbent_sensitivity": (.30, .10, margin)}
    forecast = {}
    for name, (win, loss, limit) in scenarios.items():
        incumbent = name.startswith("incumbent")
        def applicable(n):
            marginal = power(n, win, loss, limit)
            return max(0., 2 * marginal - 1) if incumbent else marginal
        floor = power(60, win, loss, limit)
        count = next(n for n in range(60, 3601, 6) if applicable(n) >= 0.8)
        forecast[name] = {"win": win, "loss": loss, "margin": limit, "floor_marginal_power": floor,
                          "floor_power_lower_bound": applicable(60), "first_balanced_targets": count,
                          "power_at_balanced_targets": applicable(count)}
    counts = sorted({60, *(row["first_balanced_targets"] for row in forecast.values())})
    return {"scenarios": forecast, "floor_zero_discordance_interval": paired(0, 0, 60)[1:],
            "workloads": [{"targets": n, "balanced_extensions": (n-60)//6, "accepted_witnesses": n,
                           "matched_canonical": 4*n, "matched_anchor_extra": 96, "deployment": 3*n,
                           "replay_maximum": 2*n, "live_calls_maximum": 4*n+96} for n in counts]}
