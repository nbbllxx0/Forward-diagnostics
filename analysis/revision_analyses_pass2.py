"""Deterministic zero-LLM-call revision analyses for AEI upgrade blockers B1, B3, and B4.

Strictly read-only on:
  - data/live_baseline
  - data/multi_model

Never modifies the evaluation protocol, metric code, data splits, or test targets.
Writes all outputs strictly inside ./results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Optional

import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import xlogy
from scipy.stats import binomtest, norm
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_ROOT = REPO_ROOT / "data" / "live_baseline"
MM_ROOT = REPO_ROOT / "data" / "multi_model"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inverse_repair.cell_forward import raster as cell_raster  # noqa: E402
from inverse_repair.controller import (  # noqa: E402
    best_candidate,
    coordinates,
    derivative_free,
    design,
    finite_difference,
    local,
    numerical_policy,
    objective,
)
from inverse_repair.geometry import BOUNDS, TASKS, geometry_ok, solid_area, strip_membership  # noqa: E402
from inverse_repair.harness import digest, eligible  # noqa: E402
from inverse_repair.packet import ACTION_RESULT, forward_pass, maximum, residual  # noqa: E402
from inverse_repair.physics import Physics  # noqa: E402

WORK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = WORK_DIR / "results"
CANONICAL_SEED = 43101
ARMS = ("aware", "blind")
MODELS = [
    {"key": "gpt61_sol_high", "label": "GPT-6.1-Sol (high)", "provider": "OpenAI", "effort": "high"},
    {"key": "gpt6_astra_medium", "label": "GPT-6-Astra (medium)", "provider": "OpenAI", "effort": "medium"},
    {"key": "claude_opus_5_5_high", "label": "Claude Opus 5.5 (high)", "provider": "Anthropic", "effort": "high"},
    {"key": "claude_sonnet_5_5_high", "label": "Claude Sonnet 5.5 (high)", "provider": "Anthropic", "effort": "high"},
]
REGIMES = ("strict", "decoupled")


# ---------------------------------------------------------------------------
# IO and statistical helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Optional[list[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def bernoulli_kl_bounds(n: int, tail: float) -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(n + 1)
    p = k / n
    cutoff = -math.log(tail) / n

    def search(lower: bool) -> np.ndarray:
        lo, hi = (np.zeros_like(p), p.copy()) if lower else (p.copy(), np.ones_like(p))
        for _ in range(60):
            mid = (lo + hi) / 2.0
            with np.errstate(divide="ignore", invalid="ignore"):
                kl = xlogy(p, p) + xlogy(1.0 - p, 1.0 - p) - xlogy(p, mid) - xlogy(1.0 - p, 1.0 - mid)
            move_up = (kl > cutoff) if lower else (kl <= cutoff)
            lo = np.where(move_up, mid, lo)
            hi = np.where(move_up, hi, mid)
        return (lo + hi) / 2.0

    return search(True), search(False)


def paired_kl_ci(wins: int, losses: int, n: int, tail: float = 0.05 / 12.0) -> tuple[float, float, float]:
    lo, hi = bernoulli_kl_bounds(n, tail)
    gain = (wins - losses) / n
    return 100.0 * gain, 100.0 * float(lo[wins] - hi[losses]), 100.0 * float(hi[wins] - lo[losses])


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z = float(norm.isf(alpha / 2.0))
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def newcombe_wilson_paired_ci(a_vec: list[int], b_vec: list[int], alpha: float = 0.05) -> tuple[float, float]:
    """Newcombe (1998) Method 10 paired Wilson score interval in percentage points."""
    n = len(a_vec)
    if n == 0:
        return 0.0, 0.0
    a = sum(1 for x, y in zip(a_vec, b_vec) if x == 1 and y == 1)  # both pass
    b = sum(1 for x, y in zip(a_vec, b_vec) if x == 1 and y == 0)  # aware win
    c = sum(1 for x, y in zip(a_vec, b_vec) if x == 0 and y == 1)  # aware loss
    d = sum(1 for x, y in zip(a_vec, b_vec) if x == 0 and y == 0)  # both fail
    l1, u1 = wilson_interval(a + b, n, alpha)
    l2, u2 = wilson_interval(a + c, n, alpha)
    p1 = (a + b) / n
    p2 = (a + c) / n
    diff = p1 - p2

    # Correlation term phi with continuity correction when needed (Newcombe 1998 Eq. 10)
    denom_prod = (a + b) * (c + d) * (a + c) * (b + d)
    if denom_prod <= 0:
        phi = 0.0
    else:
        num = a * d - b * c
        if num > 0:
            phi = max(0.0, num - n / 2.0) / math.sqrt(denom_prod)
        else:
            phi = num / math.sqrt(denom_prod)

    delta_lo = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    delta_hi = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return 100.0 * max(-1.0, diff - delta_lo), 100.0 * min(1.0, diff + delta_hi)


def paired_stats(a_vec: list[int], b_vec: list[int]) -> dict[str, Any]:
    n = len(a_vec)
    wins = sum(1 for x, y in zip(a_vec, b_vec) if x == 1 and y == 0)
    losses = sum(1 for x, y in zip(a_vec, b_vec) if x == 0 and y == 1)
    both_pass = sum(1 for x, y in zip(a_vec, b_vec) if x == 1 and y == 1)
    both_fail = sum(1 for x, y in zip(a_vec, b_vec) if x == 0 and y == 0)
    gain_pp, kl12_lo, kl12_hi = paired_kl_ci(wins, losses, n, tail=0.05 / 12.0)
    _, kl48_lo, kl48_hi = paired_kl_ci(wins, losses, n, tail=0.05 / 48.0)
    _, kl96_lo, kl96_hi = paired_kl_ci(wins, losses, n, tail=0.05 / 96.0)
    nw_lo, nw_hi = newcombe_wilson_paired_ci(a_vec, b_vec, alpha=0.05)
    nw3_lo, nw3_hi = newcombe_wilson_paired_ci(a_vec, b_vec, alpha=0.05 / 3.0)
    disc = wins + losses
    mcnemar_p = 1.0 if disc == 0 else float(binomtest(min(wins, losses), disc, 0.5, alternative="two-sided").pvalue)
    return {
        "n": n,
        "a_pass": sum(a_vec),
        "b_pass": sum(b_vec),
        "wins": wins,
        "losses": losses,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "gain_pp": round(gain_pp, 2),
        "kl_single_model_95": [round(kl12_lo, 2), round(kl12_hi, 2)],
        "kl_4model_95": [round(kl48_lo, 2), round(kl48_hi, 2)],
        "kl_8row_95": [round(kl96_lo, 2), round(kl96_hi, 2)],
        "nw_95": [round(nw_lo, 2), round(nw_hi, 2)],
        "nw_bonf3_95": [round(nw3_lo, 2), round(nw3_hi, 2)],
        "mcnemar_p": mcnemar_p,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


# ---------------------------------------------------------------------------
# Data loading (strictly read-only)
# ---------------------------------------------------------------------------

def load_all_inputs() -> dict[str, Any]:
    config = tomllib.loads((REPO_ROOT / "study.toml").read_text(encoding="utf-8"))
    budget = json.loads((BASELINE_ROOT / "runs/dev-v2/budget.json").read_text(encoding="utf-8"))["tasks"]
    plan = json.loads((BASELINE_ROOT / "runs/dev-v2/five_target/plan.json").read_text(encoding="utf-8"))
    targets = read_jsonl(BASELINE_ROOT / "runs/full/targets.jsonl")
    starts_rows = read_jsonl(BASELINE_ROOT / "runs/full/starts.jsonl")
    handoffs_orig = read_jsonl(BASELINE_ROOT / "runs/full/handoffs.jsonl")
    decisions_orig = read_jsonl(BASELINE_ROOT / "runs/full/decisions.jsonl")
    ledger_orig = read_jsonl(BASELINE_ROOT / "runs/full/ledger.jsonl")
    witnesses = read_jsonl(BASELINE_ROOT / "runs/full/witnesses.jsonl")

    bundles: dict[str, list] = {}
    for row in starts_rows:
        if row.get("arm") == "numerical" and row.get("repeat_seed") == CANONICAL_SEED:
            bundles[row["target_id"]] = row["bundle"]
    assert len(bundles) == len(targets) == 60

    wit_map = {
        (w["task"], w["family"], w["draw_index"]): w
        for w in witnesses
        if w.get("accepted")
    }

    caps_min = {task: [w["cap"] for w in budget[task]["workloads"]] for task in TASKS}
    caps_sec = {task: [60.0 * w["cap"] for w in budget[task]["workloads"]] for task in TASKS}
    reserves_min = {
        task: {
            "seed_bundle": budget[task]["workloads"][0]["component_minutes"]["seed_bundle"],
            "forward": budget[task]["workloads"][0]["component_minutes"]["initial_forward"],
            "checker": budget[task]["workloads"][0]["component_minutes"]["checker"],
            "decision": float(plan["decision_reserve_minutes"]),
        }
        for task in TASKS
    }

    # Index original canonical handoffs & decisions by (arm, target_id)
    orig_ho_by_key: dict[tuple[str, str, int], dict] = {}
    for h in handoffs_orig:
        if h.get("canonical"):
            orig_ho_by_key[(h["arm"], h["target_id"], int(h["checkpoint"]))] = h

    orig_dec_by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for d in decisions_orig:
        if d.get("canonical"):
            orig_dec_by_key[(d["arm"], d["target_id"])].append(d)
    for k in orig_dec_by_key:
        orig_dec_by_key[k].sort(key=lambda r: int(r["decision_index"]))

    orig_led_by_id = {e["event_id"]: e for e in ledger_orig}

    # Load multi-model episode JSONs
    mm_episodes: dict[str, dict[tuple[str, int, str], dict]] = {}
    for mdir_name in (
        "gpt61_sol_high_decoupled",
        "gpt6_astra_medium",
        "claude_opus_5_5_high",
        "claude_sonnet_5_5_high",
    ):
        ep_map: dict[tuple[str, int, str], dict] = {}
        ep_dir = MM_ROOT / "runs" / mdir_name / "episodes"
        for p in sorted(ep_dir.glob("*.json")):
            ep = json.loads(p.read_text(encoding="utf-8"))
            sc = ep["scope"]
            ep_map[(sc["target_id"], int(sc["repeat_seed"]), sc["arm"])] = ep
        mm_episodes[mdir_name] = ep_map

    return {
        "config": config,
        "budget": budget,
        "plan": plan,
        "targets": {t["target_id"]: t for t in targets},
        "target_order": [t["target_id"] for t in targets],
        "bundles": bundles,
        "wit_map": wit_map,
        "caps_min": caps_min,
        "caps_sec": caps_sec,
        "reserves_min": reserves_min,
        "handoffs_orig": handoffs_orig,
        "decisions_orig": decisions_orig,
        "orig_ho_by_key": orig_ho_by_key,
        "orig_dec_by_key": orig_dec_by_key,
        "orig_led_by_id": orig_led_by_id,
        "mm_episodes": mm_episodes,
    }


def select_target_ids(inputs: dict[str, Any], mode: str) -> list[str]:
    if mode == "full":
        return list(inputs["target_order"])
    # Balanced 12-target subset (4 per task: 2 positive/low + 2 negative/high including anchors)
    picked: list[str] = []
    for task in TASKS:
        task_ids = [tid for tid in inputs["target_order"] if inputs["targets"][tid]["task"] == task]
        picked.extend([task_ids[0], task_ids[1], task_ids[10], task_ids[11]])
    return picked


# ---------------------------------------------------------------------------
# Deterministic Numerical Controllers for B1 & B3 (self-contained, zero LLM)
# ---------------------------------------------------------------------------

def run_numerical_step_curve(
    inputs: dict[str, Any],
    physics: Physics,
    target_ids: list[str],
    max_steps: int = 20,
) -> dict[str, Any]:
    """Run unmodified `numerical_policy` for up to `max_steps` decisions within caps[1],
    recording verified pass at every step K=1..max_steps and cumulative forward evaluations."""
    settings = inputs["config"]["controller"]
    per_target: list[dict[str, Any]] = []

    for tid in target_ids:
        trow = inputs["targets"][tid]
        task = trow["task"]
        target = trow["target"]
        bundle = inputs["bundles"][tid]
        cap_s = inputs["caps_sec"][task][1]
        checker_reserve_s = 60.0 * inputs["reserves_min"][task]["checker"]
        seed_prep_s = 60.0 * inputs["reserves_min"][task]["seed_bundle"]

        t_start = time.perf_counter()
        candidates = [{"id": f"g{i}", "coordinates": list(g), "provenance": lbl} for i, (lbl, g) in enumerate(bundle)]
        observations: dict[str, dict] = {}
        fwd_evals = 0

        def eval_fwd(g: list[float]) -> dict:
            nonlocal fwd_evals
            fwd_evals += 1
            return physics.forward(task, g)

        observations["g0"] = eval_fwd(candidates[0]["coordinates"])
        previous, current, alternate_used = None, "g0", False

        step_records: list[dict[str, Any]] = []
        stopped = False
        for step_idx in range(1, max_steps + 1):
            elapsed_s = seed_prep_s + (time.perf_counter() - t_start)
            if stopped or elapsed_s + checker_reserve_s >= cap_s:
                last = step_records[-1]
                step_records.append({
                    "step": step_idx,
                    "action": "carried",
                    "fwd_evals": fwd_evals,
                    "elapsed_s": elapsed_s,
                    "best_cid": last["best_cid"],
                    "best_geom": last["best_geom"],
                    "best_fwd_res": last["best_fwd_res"],
                })
                continue

            dec = numerical_policy(task, target, observations, alternate_used, previous, settings, step_idx)
            if dec.action == "stop":
                stopped = True
            elif dec.action == "restart":
                if not alternate_used:
                    observations["g1"] = eval_fwd(candidates[1]["coordinates"])
                    alternate_used = True
                current, previous = "g1", None
            else:
                trials: list[tuple[list[float], dict]] = []

                def trial_fn(g: list[float], kind: str) -> dict:
                    res = eval_fwd(g)
                    if kind == "trial":
                        trials.append((g, res))
                    return res

                geom = next(c["coordinates"] for c in candidates if c["id"] == current)
                base_obs = observations[current]
                if dec.action == "repair_derivative_free":
                    derivative_free(task, target, geom, trial_fn, settings["radii"][0])
                    previous = None
                else:
                    rad = dict(zip(("repair_small", "repair_medium", "repair_large"), settings["radii"]))[dec.action]
                    previous, _ = local(task, target, geom, base_obs, trial_fn, settings, rad, previous)
                if trials:
                    def rank(item: tuple[list[float], dict]) -> float:
                        res = item[1]
                        return maximum(task, residual(task, res["response"], target)) if eligible(res) else float("inf")

                    best_g, best_r = min(trials, key=rank)
                    new_id = f"g{len(candidates)}"
                    candidates.append({"id": new_id, "coordinates": best_g, "provenance": dec.action})
                    observations[new_id] = best_r
                    if previous is None:
                        current = best_candidate(task, target, observations) or current
                    elif previous["accepted"]:
                        current = new_id

            best_cid = best_candidate(task, target, observations)
            best_geom = next((c["coordinates"] for c in candidates if c["id"] == best_cid), None)
            best_res = (
                maximum(task, residual(task, observations[best_cid]["response"], target))
                if best_cid is not None
                else float("inf")
            )
            step_records.append({
                "step": step_idx,
                "action": dec.action,
                "fwd_evals": fwd_evals,
                "elapsed_s": seed_prep_s + (time.perf_counter() - t_start),
                "best_cid": best_cid,
                "best_geom": best_geom,
                "best_fwd_res": best_res,
            })

        # Verify distinct best geometries encountered across steps (cached by geometry hash)
        ver_cache: dict[str, dict] = {}
        for sr in step_records:
            g = sr["best_geom"]
            if g is None:
                sr["verified_pass"] = False
                sr["status"] = "no_nomination"
            else:
                gh = digest(tuple(g))
                if gh not in ver_cache:
                    ver_cache[gh] = physics.verify(task, g, target)
                sr["verified_pass"] = ver_cache[gh]["status"] == "verified_pass"
                sr["status"] = ver_cache[gh]["status"]

        final_sr = step_records[-1]
        per_target.append({
            "target_id": tid,
            "task": task,
            "cap_s": round(cap_s, 4),
            "final_status": final_sr["status"],
            "final_verified_pass": final_sr["verified_pass"],
            "final_fwd_evals": final_sr["fwd_evals"],
            "final_elapsed_s": round(final_sr["elapsed_s"], 5),
            "final_fwd_res": round(final_sr["best_fwd_res"], 5) if math.isfinite(final_sr["best_fwd_res"]) else None,
            "steps": [
                {
                    "step": sr["step"],
                    "action": sr["action"],
                    "fwd_evals": sr["fwd_evals"],
                    "verified_pass": sr["verified_pass"],
                    "best_fwd_res": round(sr["best_fwd_res"], 5) if math.isfinite(sr["best_fwd_res"]) else None,
                }
                for sr in step_records
            ],
        })

    # Aggregate pass count by step K and by forward-eval budget B
    by_step = []
    for k in range(1, max_steps + 1):
        passes = sum(1 for r in per_target if r["steps"][k - 1]["verified_pass"])
        by_task = {
            task: sum(1 for r in per_target if r["task"] == task and r["steps"][k - 1]["verified_pass"])
            for task in TASKS
        }
        med_evals = median(r["steps"][k - 1]["fwd_evals"] for r in per_target)
        by_step.append({
            "step": k,
            "pass_count": passes,
            "n": len(per_target),
            "rate_pct": round(100.0 * passes / len(per_target), 2),
            "by_task": by_task,
            "median_fwd_evals": round(med_evals, 2),
        })

    return {"per_target": per_target, "by_step": by_step}


def run_time_matched_multistart_numerical(
    inputs: dict[str, Any],
    physics: Physics,
    target_ids: list[str],
    cap_scale: float = 1.0,
) -> dict[str, Any]:
    """Self-contained deterministic adaptive trust-region + multi-start numerical ceiling
    strictly inside `caps[1]` (using only Physics.forward during search and one Physics.verify at handoff).
    Also records exact final geometry and forward/verifier responses for B3 rib-cell audit."""
    settings = inputs["config"]["controller"]
    per_target: list[dict[str, Any]] = []

    for tid in target_ids:
        trow = inputs["targets"][tid]
        task = trow["task"]
        target = trow["target"]
        bundle = inputs["bundles"][tid]
        cap_s = cap_scale * inputs["caps_sec"][task][1]
        checker_reserve_s = 60.0 * inputs["reserves_min"][task]["checker"]
        seed_prep_s = 60.0 * inputs["reserves_min"][task]["seed_bundle"]
        # Reserve generous safety margin so total wall time (opt + checker) stays strictly inside cap_s
        opt_deadline_s = max(0.05, cap_s - seed_prep_s - max(checker_reserve_s * 1.5, 0.35 if task == "cell" else 0.05))

        t0 = time.perf_counter()
        rng = np.random.default_rng(100000 + int(tid.split("-")[1]))
        dim = len(BOUNDS[task][0])

        fwd_evals = 0
        best_geom: Optional[list[float]] = None
        best_obs: Optional[dict] = None
        best_res = float("inf")

        def eval_fwd(g: list[float]) -> dict:
            nonlocal fwd_evals, best_geom, best_obs, best_res
            fwd_evals += 1
            res = physics.forward(task, g)
            if eligible(res):
                val = maximum(task, residual(task, res["response"], target))
                if val < best_res:
                    best_res = val
                    best_geom = list(g)
                    best_obs = res
            return res

        # Deterministic sequence of starts: bundle g0, g1, then Halton/seeded random feasible geometries
        starts_queue: list[list[float]] = [list(bundle[0][1]), list(bundle[1][1])]
        starts_tried = 0
        stop_cause = "time_budget"

        while time.perf_counter() - t0 < opt_deadline_s:
            if starts_tried < len(starts_queue):
                g_cur = starts_queue[starts_tried]
            else:
                # Sample valid geometry inside box & domain rules
                g_cur = None
                for _ in range(50):
                    cand = design(task, rng.uniform(0.0, 1.0, size=dim))
                    if geometry_ok(task, cand):
                        g_cur = cand
                        break
                if g_cur is None:
                    break
            starts_tried += 1
            obs_cur = eval_fwd(g_cur)
            if best_res <= 0.15:
                stop_cause = "converged_residual"
                break

            radius = settings["radii"][1]
            prev = None
            for _it in range(8):
                if time.perf_counter() - t0 >= opt_deadline_s:
                    break
                if not eligible(obs_cur):
                    break
                # Local trust-region step
                trials: list[tuple[list[float], dict]] = []

                def tr_eval(g: list[float], kind: str) -> dict:
                    r = eval_fwd(g)
                    if kind == "trial":
                        trials.append((g, r))
                    return r

                prev, prop = local(task, target, g_cur, obs_cur, tr_eval, settings, radius, prev)
                if prev.get("accepted") and trials:
                    g_cur, obs_cur = trials[-1]
                    if prev.get("agreement", 0.0) >= settings["good_agreement"]:
                        radius = min(0.40, radius * 1.5)
                else:
                    # Fallback coordinate probe if Jacobian is singular/degenerate
                    if prev.get("condition") is None or prev["condition"] > settings["maximum_condition"]:
                        if time.perf_counter() - t0 >= opt_deadline_s:
                            break
                        df_trials: list[tuple[list[float], dict]] = []
                        derivative_free(
                            task,
                            target,
                            g_cur,
                            lambda g, k: (lambda r: (df_trials.append((g, r)), r)[1])(eval_fwd(g)),
                            max(radius, 0.15),
                        )
                        valid_df = [
                            (g, r, maximum(task, residual(task, r["response"], target)))
                            for g, r in df_trials
                            if eligible(r)
                        ]
                        if valid_df:
                            g_new, r_new, v_new = min(valid_df, key=lambda x: x[2])
                            cur_v = maximum(task, residual(task, obs_cur["response"], target))
                            if v_new < cur_v:
                                g_cur, obs_cur = g_new, r_new
                                prev = None
                            else:
                                break
                        else:
                            break
                    else:
                        radius *= 0.5
                        prev = None
                        if radius < 0.03:
                            break
                if best_res <= 0.15:
                    stop_cause = "converged_residual"
                    break
            if best_res <= 0.15:
                break

        opt_elapsed_s = time.perf_counter() - t0
        t_ver = time.perf_counter()
        ver = physics.verify(task, best_geom, target) if best_geom is not None else {"status": "no_nomination"}
        ver_elapsed_s = time.perf_counter() - t_ver
        total_elapsed_s = seed_prep_s + opt_elapsed_s + ver_elapsed_s
        within_cap = total_elapsed_s <= cap_s
        status = ver["status"] if within_cap else "over_cap_handoff"

        per_target.append({
            "target_id": tid,
            "task": task,
            "cap_s": round(cap_s, 4),
            "starts_tried": starts_tried,
            "forward_evals": fwd_evals,
            "opt_elapsed_s": round(opt_elapsed_s, 4),
            "ver_elapsed_s": round(ver_elapsed_s, 4),
            "total_elapsed_s": round(total_elapsed_s, 4),
            "within_cap": within_cap,
            "stop_cause": stop_cause,
            "status": status,
            "verified_pass": status == "verified_pass",
            "best_forward_max_residual": round(best_res, 5) if math.isfinite(best_res) else None,
            "best_geometry": best_geom,
            "best_forward_response": best_obs.get("response") if best_obs else None,
            "verifier": ver,
        })

    by_task = {}
    for task in TASKS:
        sub = [r for r in per_target if r["task"] == task]
        if not sub:
            continue
        passes = sum(1 for r in sub if r["verified_pass"])
        by_task[task] = {
            "verified_pass": passes,
            "total": len(sub),
            "rate_pct": round(100.0 * passes / len(sub), 2),
            "median_total_s": round(median(r["total_elapsed_s"] for r in sub), 4),
            "max_total_s": round(max(r["total_elapsed_s"] for r in sub), 4),
            "median_fwd_evals": round(median(r["forward_evals"] for r in sub), 1),
            "median_starts": round(median(r["starts_tried"] for r in sub), 1),
            "all_within_cap": all(r["within_cap"] for r in sub),
            "statuses": dict(Counter(r["status"] for r in sub)),
        }
    overall_pass = sum(1 for r in per_target if r["verified_pass"])
    return {
        "summary": {
            "overall_pass": overall_pass,
            "total": len(per_target),
            "overall_pct": round(100.0 * overall_pass / len(per_target), 2),
            "all_within_cap": all(r["within_cap"] for r in per_target),
            "median_total_s": round(median(r["total_elapsed_s"] for r in per_target), 4),
            "by_task": by_task,
        },
        "per_target": per_target,
    }


# ---------------------------------------------------------------------------
# Trace loader & exact deterministic replayer (for B4 & B1)
# ---------------------------------------------------------------------------

def get_canonical_episode_view(
    inputs: dict[str, Any],
    physics: Physics,
    model_key: str,
    regime: str,
    arm: str,
    tid: str,
    verify_cache: Optional[dict[tuple[str, str], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Return normalized episode structure: decisions (list), handoffs (list of 2 dicts),
    and call_latencies_s (list of floats) for a given (model, regime, arm, target_id)."""
    if model_key == "gpt61_sol_high":
        orig_ds = inputs["orig_dec_by_key"][(arm, tid)]
        orig_hs = [
            inputs["orig_ho_by_key"][(arm, tid, 1)],
            inputs["orig_ho_by_key"][(arm, tid, 2)],
        ]
        if regime == "strict":
            lats = []
            for d in orig_ds:
                ev = inputs["orig_led_by_id"].get(d.get("decision_event", ""))
                if ev is not None:
                    lats.append(60.0 * float(ev["active_minutes"]))
            return {"decisions": orig_ds, "handoffs": orig_hs, "call_latencies_s": lats, "source": "orig_full"}
        # Decoupled: use gpt61_sol_high_decoupled replay if episode was cutoff, else verify uncut orig nomination
        sol_dec_map = inputs["mm_episodes"]["gpt61_sol_high_decoupled"]
        key = (tid, CANONICAL_SEED, arm)
        if key in sol_dec_map:
            ep = sol_dec_map[key]
            lats = [float(d["elapsed_seconds"]) for d in ep["decisions"] if d.get("elapsed_seconds") is not None]
            return {"decisions": ep["decisions"], "handoffs": ep["decoupled_handoffs"], "call_latencies_s": lats, "source": "sol61_decoupled"}
        lats = []
        for d in orig_ds:
            ev = inputs["orig_led_by_id"].get(d.get("decision_event", ""))
            if ev is not None:
                lats.append(60.0 * float(ev["active_minutes"]))
        # Matches run_multi_model.py lines 689-697: if uncut original episode skipped checker due to over_cap,
        # verify its nominated geometry under decoupled regime (cap=None).
        trow = inputs["targets"][tid]
        dec_hs = []
        for row in orig_hs:
            r_copy = dict(row)
            r_copy["cap"] = None
            if row.get("checker") is not None:
                r_copy["status"] = row["checker"]["status"]
            elif row.get("geometry") is not None:
                gh = digest(tuple(row["geometry"]))
                ckey = (tid, gh)
                if verify_cache is not None and ckey in verify_cache:
                    chk = verify_cache[ckey]
                else:
                    chk = physics.verify(trow["task"], row["geometry"], trow["target"])
                    if verify_cache is not None:
                        verify_cache[ckey] = chk
                r_copy["checker"] = chk
                r_copy["status"] = chk["status"]
            else:
                r_copy["status"] = "no_nomination"
            dec_hs.append(r_copy)
        return {"decisions": orig_ds, "handoffs": dec_hs, "call_latencies_s": lats, "source": "orig_full_uncut"}

    ep = inputs["mm_episodes"][model_key][(tid, CANONICAL_SEED, arm)]
    hs = ep["strict_handoffs"] if regime == "strict" else ep["decoupled_handoffs"]
    lats = [float(d["elapsed_seconds"]) for d in ep["decisions"] if d.get("elapsed_seconds") is not None]
    return {"decisions": ep["decisions"], "handoffs": hs, "call_latencies_s": lats, "source": model_key}


def replay_episode_actions(
    inputs: dict[str, Any],
    physics: Physics,
    tid: str,
    decisions: list[dict[str, Any]],
    handoffs: list[dict[str, Any]],
    verify_cache: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically replay the recorded action sequence of an episode using Physics.forward
    (zero LLM calls) to recover the exact evaluated candidate pool `observations` at checkpoints 1 and 2,
    asserting exact geometry_hash parity on all non-null recorded handoffs, and evaluating counterfactual
    nomination fallbacks."""
    trow = inputs["targets"][tid]
    task = trow["task"]
    target = trow["target"]
    bundle = inputs["bundles"][tid]
    settings = inputs["config"]["controller"]

    candidates = [{"id": f"g{i}", "coordinates": list(g), "provenance": lbl} for i, (lbl, g) in enumerate(bundle)]
    observations: dict[str, dict] = {}
    fwd_evals = 0

    def eval_fwd(g: list[float]) -> dict:
        nonlocal fwd_evals
        fwd_evals += 1
        return physics.forward(task, g)

    observations["g0"] = eval_fwd(candidates[0]["coordinates"])
    previous, current, alternate_used = None, "g0", False
    last_nom: Optional[str] = None
    latest_eval_cid = "g0"

    # For strict-cap episodes that hit private_cutoff:forward mid-action, stop executing actions
    # when the recorded handoff had private_cutoff before the action completed!
    # Wait: let's inspect exact recorded handoff candidate_id & geometry_hash at each checkpoint.
    ck_states: list[dict[str, Any]] = []
    parity_checks = 0
    parity_matches = 0
    stopped = False

    for ck_idx in (1, 2):
        h = handoffs[ck_idx - 1]
        d = decisions[ck_idx - 1] if len(decisions) >= ck_idx else None
        stop_cause = str(h.get("stop_cause") or "")
        fallback_reason = h.get("fallback_reason")

        # Determine if decision ck_idx actually executed its action in this regime
        action_executed = False
        choice = d.get("choice") if d is not None else None
        failure = d.get("failure") if d is not None else None

        if not stopped and d is not None:
            # In strict regime, if stop_cause is private_cutoff:decision and fallback is no_decision_carry_forward
            # or private_cutoff_carry_forward before policy ran, action didn't run.
            if fallback_reason == "no_decision_carry_forward":
                pass
            elif failure is not None or choice is None:
                pass
            else:
                act = choice["action"]
                nom_choice = choice["nominate"]
                # Check if strict cap cut off during forward action (so designated wasn't produced)
                cut_during_action = (
                    stop_cause == "private_cutoff:forward"
                    and fallback_reason == "private_cutoff_carry_forward"
                )
                designated = None
                if act == "stop":
                    stopped = True
                    action_executed = True
                elif not cut_during_action:
                    action_executed = True
                    if act == "restart":
                        if not alternate_used:
                            observations["g1"] = eval_fwd(candidates[1]["coordinates"])
                            alternate_used = True
                        current, previous = "g1", None
                        designated = "g1"
                        latest_eval_cid = "g1"
                    else:
                        trials: list[tuple[list[float], dict]] = []

                        def trial_fn(g: list[float], kind: str) -> dict:
                            r = eval_fwd(g)
                            if kind == "trial":
                                trials.append((g, r))
                            return r

                        geom = next(c["coordinates"] for c in candidates if c["id"] == current)
                        base_obs = observations[current]
                        if act == "repair_derivative_free":
                            derivative_free(task, target, geom, trial_fn, settings["radii"][0])
                            previous = None
                        else:
                            rad = dict(zip(("repair_small", "repair_medium", "repair_large"), settings["radii"]))[act]
                            previous, _ = local(task, target, geom, base_obs, trial_fn, settings, rad, previous)
                        if trials:
                            def rank(item: tuple[list[float], dict]) -> float:
                                r = item[1]
                                return maximum(task, residual(task, r["response"], target)) if eligible(r) else float("inf")

                            g_best, r_best = min(trials, key=rank)
                            designated = f"g{len(candidates)}"
                            candidates.append({"id": designated, "coordinates": g_best, "provenance": act})
                            observations[designated] = r_best
                            latest_eval_cid = designated
                            if previous is None:
                                current = best_candidate(task, target, observations) or current
                            elif previous["accepted"]:
                                current = designated

                # Update last_nom following harness.py lines 218-229
                if cut_during_action:
                    if nom_choice is None:
                        last_nom = None
                else:
                    cid = designated if nom_choice == ACTION_RESULT else nom_choice
                    if nom_choice is None:
                        last_nom = None
                    elif eligible(observations.get(cid)):
                        last_nom = cid

        # Parity check against recorded handoff geometry_hash when recorded handoff is non-null
        rec_hash = h.get("geometry_hash")
        if rec_hash is not None:
            parity_checks += 1
            rep_entry = next((c for c in candidates if c["id"] == last_nom), None)
            rep_hash = None if rep_entry is None else digest(tuple(rep_entry["coordinates"]))
            if rep_hash == rec_hash:
                parity_matches += 1

        # Helper to verify any candidate_id (cached)
        def verify_cid(cid: Optional[str]) -> tuple[bool, str, Optional[str]]:
            if cid is None:
                return False, "no_nomination", None
            entry = next((c for c in candidates if c["id"] == cid), None)
            if entry is None:
                return False, "no_nomination", None
            gh = digest(tuple(entry["coordinates"]))
            ckey = (tid, gh)
            if ckey not in verify_cache:
                verify_cache[ckey] = physics.verify(task, entry["coordinates"], target)
            st = verify_cache[ckey]["status"]
            return st == "verified_pass", st, gh

        rec_pass = h["status"] == "verified_pass"
        rec_status = h["status"]
        rec_over_cap = rec_status == "over_cap_handoff" or (
            h.get("cap") is not None and float(h.get("deployment_minutes", 0.0)) > float(h["cap"])
        )

        # Explicit null check: did the model explicitly output `nominate: null` causing this checkpoint's no_nomination?
        # Specifically: recorded candidate_id is None AND either current decision had choice.nominate is None,
        # OR a prior decision had choice.nominate is None (carried forward) with no valid nomination since.
        explicit_null_here = (
            h.get("candidate_id") is None
            and any(
                (dec.get("choice") is not None and dec["choice"].get("nominate") is None)
                for dec in decisions[:ck_idx]
            )
            and not any(
                (dec.get("choice") is not None and dec["choice"].get("nominate") is not None)
                for dec in decisions[:ck_idx]
            )
        )
        # More exact: trace whether the last non-failed decision up to ck_idx explicitly chose nominate: null
        last_valid_nom = "UNSET"
        for dec in decisions[:ck_idx]:
            if dec.get("choice") is not None:
                last_valid_nom = dec["choice"].get("nominate")
        explicit_null_cause = (h.get("candidate_id") is None) and (last_valid_nom is None)

        best_cid = best_candidate(task, target, observations)
        best_pass_raw, best_status_raw, _ = verify_cid(best_cid)
        latest_pass_raw, latest_status_raw, _ = verify_cid(latest_eval_cid)

        # In strict regime, a counterfactual nomination still cannot bypass a strict wall-time overrun!
        # Check if episode's prefix cost + checker reserve fits within cap (if cap is not None).
        # Specifically: if `h["cap"] is not None`, check whether `deployment_minutes + checker_reserve <= cap`
        # when recorded had no_nomination (so checker was not charged yet in recorded deployment_minutes).
        cap_val = h.get("cap")
        checker_res = inputs["reserves_min"][task]["checker"]
        fits_strict_cap = True
        if cap_val is not None:
            dep_min = float(h.get("deployment_minutes", 0.0))
            if h.get("candidate_id") is None:
                fits_strict_cap = (dep_min + checker_res) <= float(cap_val)
            else:
                fits_strict_cap = (not rec_over_cap) and (dep_min <= float(cap_val))

        # CF1: explicit nominate: null -> best evaluated candidate
        if explicit_null_cause:
            cf1_pass = bool(best_pass_raw and fits_strict_cap)
            cf1b_pass = bool(latest_pass_raw and fits_strict_cap)
        else:
            cf1_pass = rec_pass
            cf1b_pass = rec_pass

        # CF2: any no_nomination (explicit null OR invalid_output OR cutoff with no prior nom) -> best evaluated candidate
        if h.get("candidate_id") is None:
            cf2_pass = bool(best_pass_raw and fits_strict_cap)
        else:
            cf2_pass = rec_pass

        # CF_pool: best evaluated candidate in episode's evaluated pool (ignoring nomination choice, respecting strict cap)
        cf_pool_pass = bool(best_pass_raw and fits_strict_cap)

        ck_states.append({
            "checkpoint": ck_idx,
            "recorded_status": rec_status,
            "recorded_pass": rec_pass,
            "recorded_candidate_id": h.get("candidate_id"),
            "explicit_null_cause": explicit_null_cause,
            "fits_strict_cap": fits_strict_cap,
            "evaluated_cids": list(observations.keys()),
            "n_evaluated_candidates": len(observations),
            "fwd_evals_so_far": fwd_evals,
            "best_eval_cid": best_cid,
            "best_eval_pass_unconstrained": best_pass_raw,
            "latest_eval_cid": latest_eval_cid,
            "latest_eval_pass_unconstrained": latest_pass_raw,
            "cf1_null_to_best_pass": cf1_pass,
            "cf1b_null_to_latest_pass": cf1b_pass,
            "cf2_any_nonom_to_best_pass": cf2_pass,
            "cf_pool_best_pass": cf_pool_pass,
        })

    return {
        "target_id": tid,
        "task": task,
        "fwd_evals_total": fwd_evals,
        "parity_checks": parity_checks,
        "parity_matches": parity_matches,
        "checkpoints": ck_states,
    }


# ---------------------------------------------------------------------------
# Analysis B3: Periodic Rib-Cell Discretization & Probe Pathology Audit
# ---------------------------------------------------------------------------

def run_b3_analysis(
    inputs: dict[str, Any],
    physics: Physics,
    target_ids: list[str],
    multistart_result: dict[str, Any],
) -> dict[str, Any]:
    settings = inputs["config"]["controller"]
    cell_cfg = inputs["config"]["cell"]
    cell_ids = [tid for tid in target_ids if inputs["targets"][tid]["task"] == "cell"]
    probe_h = float(settings["probe_fraction"])  # 0.04
    lo_c, hi_c = BOUNDS["cell"][0][0], BOUNDS["cell"][1][0]
    span_w = hi_c - lo_c  # 0.085
    delta_w = probe_h * span_w  # 0.0034
    n_raster = int(cell_cfg["raster_resolution"])  # 52
    pitch_hv = 1.0 / n_raster
    pitch_diag = 1.0 / (n_raster * math.sqrt(2.0))

    # Exact pixel count helper on 52x52 grid
    pts52 = (np.indices((n_raster, n_raster)).reshape(2, -1).T + 0.5) / n_raster

    def count_flipped_pixels(w_base: list[float], w_pert: list[float]) -> int:
        s0 = strip_membership(pts52, w_base)
        s1 = strip_membership(pts52, w_pert)
        return int(np.sum(s0 != s1))

    def probe_audit_at_geometry(geom: list[float], target: list[float]) -> dict[str, Any]:
        f_base = physics.forward("cell", geom)
        v_base = physics.verify("cell", geom, target)
        z = coordinates("cell", geom)
        r0 = objective("cell", f_base, target)
        zero_flags, flip_counts, cols = [], [], []
        for i in range(4):
            sign = 1.0 if z[i] + probe_h <= 1.0 else -1.0
            h_signed = sign * probe_h
            q = z.copy()
            q[i] += h_signed
            g_pert = design("cell", q)
            flips = count_flipped_pixels(geom, g_pert)
            f_pert = physics.forward("cell", g_pert)
            r1 = objective("cell", f_pert, target)
            col = (r1 - r0) / h_signed
            cols.append(col)
            zero_flags.append(bool(np.allclose(col, 0.0, atol=1e-15)))
            flip_counts.append(flips)
        jac = np.column_stack(cols)
        svals = np.linalg.svd(jac, compute_uv=False)
        rank = int(np.sum(svals > 1e-10))
        cond = float(svals[0] / max(svals[-1], 1e-15)) if svals[0] > 1e-15 else float("inf")
        y_ras = np.asarray(f_base["response"], dtype=float)
        y_m42 = np.asarray(v_base["fine"], dtype=float)
        y_m24 = np.asarray(v_base["medium"], dtype=float)
        y_tgt = np.asarray(target, dtype=float)
        diff_rm = np.abs(y_ras - y_m42)
        guard = np.abs(y_m42 - y_m24)
        ver_err = np.abs(y_m42 - y_tgt)
        return {
            "zero_probes": sum(zero_flags),
            "zero_probes_hv": sum(zero_flags[:2]),
            "zero_probes_diag": sum(zero_flags[2:]),
            "flip_counts": flip_counts,
            "jacobian_rank": rank,
            "condition": None if not math.isfinite(cond) else round(cond, 2),
            "cond_exceeds_max": (not math.isfinite(cond)) or (cond > settings["maximum_condition"]),
            "fwd_max_res": round(maximum("cell", residual("cell", y_ras, y_tgt)), 5),
            "ver_max_err": round(float(np.max(ver_err)), 6),
            "max_raster_vs_mesh": round(float(np.max(diff_rm)), 6),
            "comp_raster_vs_mesh_signed": [round(float(x), 6) for x in (y_ras - y_m42)],
            "max_guard": round(float(np.max(guard)), 6),
            "verifier_status": v_base["status"],
        }

    # Index multi-start results for cell targets
    ms_by_tid = {r["target_id"]: r for r in multistart_result["per_target"] if r["task"] == "cell"}

    per_target_rows: list[dict[str, Any]] = []
    g0_audits, g1_audits, wit_audits = [], [], []
    ms_audits = []

    for tid in cell_ids:
        trow = inputs["targets"][tid]
        target = trow["target"]
        g0 = inputs["bundles"][tid][0][1]
        g1 = inputs["bundles"][tid][1][1]
        wit = inputs["wit_map"][(trow["task"], trow["family"], trow["draw_index"])]
        g_wit = wit["geometry"]

        a_g0 = probe_audit_at_geometry(g0, target)
        a_g1 = probe_audit_at_geometry(g1, target)
        f_wit = physics.forward("cell", g_wit)
        v_wit = physics.verify("cell", g_wit, target)
        y_wit_ras = np.asarray(f_wit["response"], dtype=float)
        y_wit_m42 = np.asarray(v_wit["fine"], dtype=float)
        y_wit_guard = np.asarray(v_wit["discretization_guard"], dtype=float)
        wit_fwd_res = maximum("cell", residual("cell", y_wit_ras, target))
        wit_diff = np.abs(y_wit_ras - y_wit_m42)
        wit_area_diff = float(f_wit["raster_fraction"]) - float(solid_area(tuple(g_wit)))

        # Multi-start final geometry discrepancy
        msr = ms_by_tid[tid]
        ms_y_ras = np.asarray(msr["best_forward_response"], dtype=float)
        ms_ver = msr["verifier"]
        ms_y_m42 = np.asarray(ms_ver["fine"], dtype=float)
        ms_guard = np.asarray(ms_ver["discretization_guard"], dtype=float)
        ms_err = np.asarray(ms_ver["error"], dtype=float)
        ms_diff_rm = np.abs(ms_y_ras - ms_y_m42)

        g0_audits.append(a_g0)
        g1_audits.append(a_g1)
        wit_info = {
            "target_id": tid,
            "wit_fwd_max_res": round(wit_fwd_res, 5),
            "wit_fwd_pass": bool(wit_fwd_res <= 1.0),
            "wit_max_raster_vs_mesh": round(float(np.max(wit_diff)), 6),
            "wit_signed_bias": [round(float(x), 6) for x in (y_wit_ras - y_wit_m42)],
            "wit_max_guard": round(float(np.max(y_wit_guard)), 6),
            "wit_area_diff": round(wit_area_diff, 5),
            "wit_ver_status": v_wit["status"],
        }
        wit_audits.append(wit_info)
        ms_info = {
            "target_id": tid,
            "ms_status": msr["status"],
            "ms_fwd_res": msr["best_forward_max_residual"],
            "ms_fwd_pass": bool(msr["best_forward_max_residual"] is not None and msr["best_forward_max_residual"] <= 1.0),
            "ms_ver_max_err": round(float(np.max(ms_err)), 6),
            "ms_max_guard": round(float(np.max(ms_guard)), 6),
            "ms_max_err_plus_guard": round(float(np.max(ms_err + ms_guard)), 6),
            "ms_max_raster_vs_mesh": round(float(np.max(ms_diff_rm)), 6),
            "ms_starts": msr["starts_tried"],
            "ms_fwd_evals": msr["forward_evals"],
        }
        ms_audits.append(ms_info)

        per_target_rows.append({
            "target_id": tid,
            "family": trow["family"],
            "g0_zero_probes": a_g0["zero_probes"],
            "g0_zero_hv": a_g0["zero_probes_hv"],
            "g0_zero_diag": a_g0["zero_probes_diag"],
            "g0_jac_rank": a_g0["jacobian_rank"],
            "g0_cond_gt_1e4": a_g0["cond_exceeds_max"],
            "g0_raster_vs_mesh": a_g0["max_raster_vs_mesh"],
            "g0_guard": a_g0["max_guard"],
            "g1_zero_probes": a_g1["zero_probes"],
            "g1_jac_rank": a_g1["jacobian_rank"],
            "g1_raster_vs_mesh": a_g1["max_raster_vs_mesh"],
            "truth_fwd_res": wit_info["wit_fwd_max_res"],
            "truth_fwd_pass": wit_info["wit_fwd_pass"],
            "truth_raster_vs_mesh": wit_info["wit_max_raster_vs_mesh"],
            "truth_guard": wit_info["wit_max_guard"],
            "ms_status": ms_info["ms_status"],
            "ms_fwd_res": ms_info["ms_fwd_res"],
            "ms_ver_err": ms_info["ms_ver_max_err"],
            "ms_guard": ms_info["ms_max_guard"],
            "ms_raster_vs_mesh": ms_info["ms_max_raster_vs_mesh"],
            "ms_evals": ms_info["ms_fwd_evals"],
            "ms_starts": ms_info["ms_starts"],
        })

    # Audit ALL recorded cell handoffs across original baseline arms (numerical, learned, frozen_*, aware, blind)
    recorded_nom_audit: dict[str, dict[str, Any]] = {}
    for arm in ("numerical", "learned", "frozen_learned_inverse", "frozen_forward_surrogate", "cold_start_classical", "aware", "blind"):
        arm_rows = [
            inputs["orig_ho_by_key"][(arm, tid, 2)]
            for tid in cell_ids
            if (arm, tid, 2) in inputs["orig_ho_by_key"]
        ]
        n_nom = 0
        n_fwd_pass = 0
        n_ver_pass = 0
        n_fwd_pass_ver_fail = 0
        n_fwd_fail_ver_pass = 0
        diffs = []
        guards = []
        for h in arm_rows:
            g = h.get("geometry")
            if g is None or h.get("checker") is None:
                continue
            n_nom += 1
            fp = bool(h.get("forward_pass"))
            vp = h.get("status") == "verified_pass"
            n_fwd_pass += int(fp)
            n_ver_pass += int(vp)
            if fp and not vp:
                n_fwd_pass_ver_fail += 1
            if (not fp) and vp:
                n_fwd_fail_ver_pass += 1
            if h["checker"].get("fine") is not None:
                f_res = physics.forward("cell", g)
                diffs.append(float(np.max(np.abs(np.asarray(f_res["response"]) - np.asarray(h["checker"]["fine"])))))
                guards.append(float(np.max(np.asarray(h["checker"]["discretization_guard"]))))
        recorded_nom_audit[arm] = {
            "nominated_and_checked": n_nom,
            "forward_pass": n_fwd_pass,
            "verified_pass": n_ver_pass,
            "forward_pass_but_verifier_fail": n_fwd_pass_ver_fail,
            "forward_fail_but_verifier_pass": n_fwd_fail_ver_pass,
            "median_raster_vs_mesh": round(median(diffs), 5) if diffs else None,
            "median_guard": round(median(guards), 5) if guards else None,
        }

    # Diagnostic sensitivity sweep (purely diagnostic on cell g0 & witness geometries; benchmark untouched)
    probe_step_sweep = []
    for h_test in (0.04, 0.10, 0.22, 0.40):
        z_cnt, tot_cnt, full_rank_cnt, rank0_cnt = 0, 0, 0, 0
        for tid in cell_ids:
            trow = inputs["targets"][tid]
            g0 = inputs["bundles"][tid][0][1]
            f0 = physics.forward("cell", g0)
            jac, probes = finite_difference("cell", trow["target"], g0, f0, lambda g, k: physics.forward("cell", g), h_test)
            for p in probes:
                tot_cnt += 1
                if p["scaled_derivative"] is not None and np.allclose(p["scaled_derivative"], 0.0, atol=1e-15):
                    z_cnt += 1
            rk = int(np.linalg.matrix_rank(jac, tol=1e-10)) if jac is not None else 0
            if rk == 3:
                full_rank_cnt += 1
            if rk == 0:
                rank0_cnt += 1
        probe_step_sweep.append({
            "probe_fraction": h_test,
            "delta_width": round(h_test * span_w, 5),
            "pitch_over_delta_w_hv": round(pitch_hv / (h_test * span_w), 2),
            "zero_probes": z_cnt,
            "total_probes": tot_cnt,
            "zero_probe_rate_pct": round(100.0 * z_cnt / tot_cnt, 1),
            "full_rank3_count": full_rank_cnt,
            "rank0_count": rank0_cnt,
            "n_targets": len(cell_ids),
        })

    # Resolution sweep on ground-truth witness geometries (n=52, 104, 156; 208 if fast)
    res_sweep = []
    for n_test in (52, 104, 156):
        errs = []
        fp_cnt = 0
        t_s = time.perf_counter()
        for tid in cell_ids:
            trow = inputs["targets"][tid]
            wit = inputs["wit_map"][(trow["task"], trow["family"], trow["draw_index"])]
            r = cell_raster(wit["geometry"], n_test, cell_cfg["poisson"])
            diff = float(np.max(np.abs(np.asarray(r["response"]) - np.asarray(trow["target"]))))
            errs.append(diff)
            if diff <= 0.01:
                fp_cnt += 1
        avg_ms = 1000.0 * (time.perf_counter() - t_s) / len(cell_ids)
        res_sweep.append({
            "raster_n": n_test,
            "pixel_pitch": round(1.0 / n_test, 5),
            "truth_median_raster_vs_mesh": round(median(errs), 5),
            "truth_max_raster_vs_mesh": round(max(errs), 5),
            "truth_forward_pass_count": fp_cnt,
            "n_targets": len(cell_ids),
            "truth_forward_pass_pct": round(100.0 * fp_cnt / len(cell_ids), 1),
            "mean_solve_ms": round(avg_ms, 2),
        })

    # Cross-domain forward-vs-verifier gap comparison at g0 AND witness geometries across all 3 tasks
    cross_domain_gap: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        tids = [tid for tid in target_ids if inputs["targets"][tid]["task"] == task]
        tol = 0.02 if task == "airfoil" else (0.01 if task == "cell" else 0.015)
        wit_gaps_norm = []
        g0_gaps_norm = []
        wit_fp = 0
        for tid in tids:
            trow = inputs["targets"][tid]
            wit = inputs["wit_map"][(trow["task"], trow["family"], trow["draw_index"])]
            f_w = physics.forward(task, wit["geometry"])
            r_w = maximum(task, residual(task, f_w["response"], trow["target"]))
            wit_gaps_norm.append(r_w)
            if r_w <= 1.0:
                wit_fp += 1

            g0 = inputs["bundles"][tid][0][1]
            f_0 = physics.forward(task, g0)
            v_0 = physics.independent(task, g0)
            if f_0.get("response") is not None and v_0.get("response") is not None:
                g0_gaps_norm.append(maximum(task, residual(task, f_0["response"], v_0["response"])))
        cross_domain_gap[task] = {
            "n_targets": len(tids),
            "tolerance": tol,
            "truth_fwd_pass_count": wit_fp,
            "truth_fwd_pass_pct": round(100.0 * wit_fp / len(tids), 1),
            "truth_median_norm_gap": round(median(wit_gaps_norm), 4),
            "truth_max_norm_gap": round(max(wit_gaps_norm), 4),
            "g0_median_norm_gap": round(median(g0_gaps_norm), 4) if g0_gaps_norm else None,
            "g0_max_norm_gap": round(max(g0_gaps_norm), 4) if g0_gaps_norm else None,
        }

    # Summary statistics across g0 + g1 combined (40 geometries, 160 probes)
    all_start_audits = g0_audits + g1_audits
    n_start_geoms = len(all_start_audits)
    tot_zero = sum(a["zero_probes"] for a in all_start_audits)
    tot_zero_hv = sum(a["zero_probes_hv"] for a in all_start_audits)
    tot_zero_diag = sum(a["zero_probes_diag"] for a in all_start_audits)
    rank_dist_g0 = dict(sorted(Counter(a["jacobian_rank"] for a in g0_audits).items()))
    rank_dist_all = dict(sorted(Counter(a["jacobian_rank"] for a in all_start_audits).items()))

    ms_fwd_le1 = [m for m in ms_audits if m["ms_fwd_pass"]]
    ms_fwd_gt1 = [m for m in ms_audits if not m["ms_fwd_pass"]]
    ms_ver_pass = [m for m in ms_audits if m["ms_status"] == "verified_pass"]
    ms_fwd_le1_ver_fail = [m for m in ms_fwd_le1 if m["ms_status"] != "verified_pass"]
    ms_fwd_gt1_ver_pass = [m for m in ms_fwd_gt1 if m["ms_status"] == "verified_pass"]

    summary = {
        "geometry_quantization": {
            "width_bounds": [lo_c, hi_c],
            "width_span": span_w,
            "probe_fraction": probe_h,
            "delta_width": round(delta_w, 6),
            "half_width_shift": round(delta_w / 2.0, 6),
            "raster_resolution": n_raster,
            "pixel_pitch_hv": round(pitch_hv, 6),
            "pitch_over_delta_w_hv": round(pitch_hv / delta_w, 3),
            "symmetric_transition_spacing_hv": round(2.0 / n_raster, 6),
            "transition_spacing_over_delta_w_hv": round((2.0 / n_raster) / delta_w, 3),
            "hv_thresholds_in_bounds": [round(3.0 / n_raster, 6), round(5.0 / n_raster, 6)],
            "hv_discrete_plateaus_in_bounds": 3,
            "pixel_pitch_diag": round(pitch_diag, 6),
            "pitch_over_delta_w_diag": round(pitch_diag / delta_w, 3),
        },
        "g0_probes": {
            "n_geometries": len(g0_audits),
            "zero_probes": sum(a["zero_probes"] for a in g0_audits),
            "total_probes": 4 * len(g0_audits),
            "zero_probe_rate_pct": round(100.0 * sum(a["zero_probes"] for a in g0_audits) / (4 * len(g0_audits)), 1),
            "zero_hv_rate_pct": round(100.0 * sum(a["zero_probes_hv"] for a in g0_audits) / (2 * len(g0_audits)), 1),
            "zero_diag_rate_pct": round(100.0 * sum(a["zero_probes_diag"] for a in g0_audits) / (2 * len(g0_audits)), 1),
            "jacobian_rank_distribution": rank_dist_g0,
            "full_rank3_rate_pct": round(100.0 * sum(1 for a in g0_audits if a["jacobian_rank"] == 3) / len(g0_audits), 1),
            "cond_exceeds_1e4_count": sum(1 for a in g0_audits if a["cond_exceeds_max"]),
            "median_raster_vs_mesh": round(median(a["max_raster_vs_mesh"] for a in g0_audits), 5),
            "range_raster_vs_mesh": [round(min(a["max_raster_vs_mesh"] for a in g0_audits), 5), round(max(a["max_raster_vs_mesh"] for a in g0_audits), 5)],
            "exceeds_0p010_tol_count": sum(1 for a in g0_audits if a["max_raster_vs_mesh"] > 0.01),
            "median_guard": round(median(a["max_guard"] for a in g0_audits), 5),
            "max_guard": round(max(a["max_guard"] for a in g0_audits), 5),
        },
        "g0_and_g1_combined_probes": {
            "n_geometries": n_start_geoms,
            "zero_probes": tot_zero,
            "total_probes": 4 * n_start_geoms,
            "zero_probe_rate_pct": round(100.0 * tot_zero / (4 * n_start_geoms), 1),
            "zero_hv_rate_pct": round(100.0 * tot_zero_hv / (2 * n_start_geoms), 1),
            "zero_diag_rate_pct": round(100.0 * tot_zero_diag / (2 * n_start_geoms), 1),
            "jacobian_rank_distribution": rank_dist_all,
            "cond_exceeds_1e4_count": sum(1 for a in all_start_audits if a["cond_exceeds_max"]),
            "median_raster_vs_mesh": round(median(a["max_raster_vs_mesh"] for a in all_start_audits), 5),
        },
        "exact_ground_truth_witnesses": {
            "n_targets": len(wit_audits),
            "forward_pass_count": sum(1 for w in wit_audits if w["wit_fwd_pass"]),
            "false_reject_count": sum(1 for w in wit_audits if not w["wit_fwd_pass"]),
            "false_reject_pct": round(100.0 * sum(1 for w in wit_audits if not w["wit_fwd_pass"]) / len(wit_audits), 1),
            "median_fwd_res_at_truth": round(median(w["wit_fwd_max_res"] for w in wit_audits), 4),
            "range_fwd_res_at_truth": [round(min(w["wit_fwd_max_res"] for w in wit_audits), 4), round(max(w["wit_fwd_max_res"] for w in wit_audits), 4)],
            "median_raster_vs_mesh": round(median(w["wit_max_raster_vs_mesh"] for w in wit_audits), 5),
            "median_guard": round(median(w["wit_max_guard"] for w in wit_audits), 5),
            "all_witnesses_verified_pass": all(w["wit_ver_status"] == "verified_pass" for w in wit_audits),
        },
        "multistart_numerical_audit": {
            "n_targets": len(ms_audits),
            "verified_pass_count": len(ms_ver_pass),
            "verified_pass_targets": [m["target_id"] for m in ms_ver_pass],
            "fwd_res_le_1_count": len(ms_fwd_le1),
            "fwd_res_gt_1_count": len(ms_fwd_gt1),
            "fwd_res_le_1_but_ver_fail_count": len(ms_fwd_le1_ver_fail),
            "fwd_res_gt_1_but_ver_pass_count": len(ms_fwd_gt1_ver_pass),
            "fwd_res_gt_1_but_ver_pass_targets": [m["target_id"] for m in ms_fwd_gt1_ver_pass],
            "median_raster_vs_mesh": round(median(m["ms_max_raster_vs_mesh"] for m in ms_audits), 5),
            "median_ver_err": round(median(m["ms_ver_max_err"] for m in ms_audits), 5),
            "median_guard": round(median(m["ms_max_guard"] for m in ms_audits), 5),
        },
        "recorded_baseline_nominations": recorded_nom_audit,
        "probe_step_sensitivity": probe_step_sweep,
        "raster_resolution_sensitivity": res_sweep,
        "cross_domain_forward_vs_verifier_gap": cross_domain_gap,
        "per_target": per_target_rows,
    }
    return summary


# ---------------------------------------------------------------------------
# Analysis B4: Abstention, Repeated-Restart, Cap-Miscalibration & Counterfactuals
# ---------------------------------------------------------------------------

def run_b4_analysis(
    inputs: dict[str, Any],
    physics: Physics,
    target_ids: list[str],
) -> dict[str, Any]:
    verify_cache: dict[tuple[str, str], dict[str, Any]] = {}
    calib_s = 60.0 * float(inputs["plan"]["decision_reserve_minutes"])  # 3.5789 s

    behavioral_rows: list[dict[str, Any]] = []
    counterfactual_rows: list[dict[str, Any]] = []
    per_target_cf_rows: list[dict[str, Any]] = []
    replay_parity = {"checks": 0, "matches": 0}

    # Also compute all-168-episode abstention & double-restart counts for the 3 extension models
    all_168_summary: dict[str, Any] = {}
    for mk in ("gpt6_astra_medium", "claude_opus_5_5_high", "claude_sonnet_5_5_high"):
        ep_map = inputs["mm_episodes"][mk]
        all_168_summary[mk] = {}
        for arm in ARMS:
            eps = [ep for (_tid, _s, a), ep in ep_map.items() if a == arm]
            n_ep = len(eps)
            null_d1 = sum(1 for e in eps if len(e["decisions"]) >= 1 and e["decisions"][0].get("choice") and e["decisions"][0]["choice"]["nominate"] is None)
            null_d2 = sum(1 for e in eps if len(e["decisions"]) >= 2 and e["decisions"][1].get("choice") and e["decisions"][1]["choice"]["nominate"] is None)
            rr = sum(
                1 for e in eps
                if len(e["decisions"]) >= 2
                and e["decisions"][0].get("choice") and e["decisions"][1].get("choice")
                and e["decisions"][0]["choice"]["action"] == "restart"
                and e["decisions"][1]["choice"]["action"] == "restart"
            )
            inv = sum(1 for e in eps for d in e["decisions"] if d.get("failure"))
            tot_calls = sum(len(e["decisions"]) for e in eps)
            all_168_summary[mk][arm] = {
                "episodes": n_ep,
                "total_calls": tot_calls,
                "null_d1": null_d1,
                "null_d2": null_d2,
                "double_restart": rr,
                "invalid_calls": inv,
            }

    # Store per-(model, regime, arm) replayed vectors for B1 reuse too
    episode_vectors: dict[tuple[str, str, str], dict[str, Any]] = {}

    for mspec in MODELS:
        mk = mspec["key"]
        for regime in REGIMES:
            arm_data: dict[str, dict[str, Any]] = {}
            for arm in ARMS:
                n = len(target_ids)
                null_d1 = null_d2 = null_both = 0
                double_restart = 0
                no_repair_ep = 0
                invalid_calls = 0
                total_calls = 0
                d1_actions = Counter()
                d2_actions = Counter()
                ck1_overcap_time = 0
                ck2_overcap_time = 0
                ck1_overcap_status = 0
                ck2_overcap_status = 0
                ck2_nonom_total = 0
                ck2_nonom_explicit_null = 0
                ck2_nonom_invalid = 0
                ck2_nonom_cutoff = 0
                ck2_nonom_other = 0
                calls_gt_calib = 0
                calls_gt_cap1 = 0
                calls_gt_cap2 = 0
                all_lats: list[float] = []
                fwd_evals_list: list[int] = []

                vec_rec = []
                vec_cf1 = []
                vec_cf1b = []
                vec_cf2 = []
                vec_pool = []
                by_task_rec = Counter()
                by_task_cf1 = Counter()
                by_task_cf1b = Counter()
                by_task_cf2 = Counter()
                by_task_pool = Counter()

                for tid in target_ids:
                    task = inputs["targets"][tid]["task"]
                    view = get_canonical_episode_view(inputs, physics, mk, regime, arm, tid, verify_cache)
                    ds = view["decisions"]
                    hs = view["handoffs"]
                    lats = view["call_latencies_s"]
                    all_lats.extend(lats)
                    cap1_s, cap2_s = inputs["caps_sec"][task]
                    for lat in lats:
                        if lat > calib_s:
                            calls_gt_calib += 1
                        if lat > cap1_s:
                            calls_gt_cap1 += 1
                        if lat > cap2_s:
                            calls_gt_cap2 += 1

                    total_calls += len(ds)
                    invalid_calls += sum(1 for d in ds if d.get("failure"))

                    c1 = ds[0].get("choice") if len(ds) >= 1 else None
                    c2 = ds[1].get("choice") if len(ds) >= 2 else None
                    if c1 is not None:
                        d1_actions[c1["action"]] += 1
                        if c1["nominate"] is None:
                            null_d1 += 1
                    if c2 is not None:
                        d2_actions[c2["action"]] += 1
                        if c2["nominate"] is None:
                            null_d2 += 1
                    if c1 is not None and c2 is not None:
                        if c1["nominate"] is None and c2["nominate"] is None:
                            null_both += 1
                        if c1["action"] == "restart" and c2["action"] == "restart":
                            double_restart += 1
                    acts = [c["action"] for c in (c1, c2) if c is not None]
                    if not any(a.startswith("repair_") for a in acts):
                        no_repair_ep += 1

                    h1, h2 = hs[0], hs[1]
                    if h1.get("cap") is not None and float(h1["deployment_minutes"]) > float(h1["cap"]):
                        ck1_overcap_time += 1
                    if h2.get("cap") is not None and float(h2["deployment_minutes"]) > float(h2["cap"]):
                        ck2_overcap_time += 1
                    if h1["status"] == "over_cap_handoff":
                        ck1_overcap_status += 1
                    if h2["status"] == "over_cap_handoff":
                        ck2_overcap_status += 1

                    # Deterministic trace replay
                    rep = replay_episode_actions(inputs, physics, tid, ds, hs, verify_cache)
                    replay_parity["checks"] += rep["parity_checks"]
                    replay_parity["matches"] += rep["parity_matches"]
                    fwd_evals_list.append(rep["fwd_evals_total"])
                    ck2 = rep["checkpoints"][1]

                    if h2["status"] == "no_nomination":
                        ck2_nonom_total += 1
                        if ck2["explicit_null_cause"]:
                            ck2_nonom_explicit_null += 1
                        elif any(d.get("failure") == "invalid_output" for d in ds):
                            ck2_nonom_invalid += 1
                        elif str(h2.get("stop_cause") or "").startswith("private_cutoff"):
                            ck2_nonom_cutoff += 1
                        else:
                            ck2_nonom_other += 1

                    v_rec = int(ck2["recorded_pass"])
                    v_cf1 = int(ck2["cf1_null_to_best_pass"])
                    v_cf1b = int(ck2["cf1b_null_to_latest_pass"])
                    v_cf2 = int(ck2["cf2_any_nonom_to_best_pass"])
                    v_pool = int(ck2["cf_pool_best_pass"])

                    vec_rec.append(v_rec)
                    vec_cf1.append(v_cf1)
                    vec_cf1b.append(v_cf1b)
                    vec_cf2.append(v_cf2)
                    vec_pool.append(v_pool)
                    by_task_rec[task] += v_rec
                    by_task_cf1[task] += v_cf1
                    by_task_cf1b[task] += v_cf1b
                    by_task_cf2[task] += v_cf2
                    by_task_pool[task] += v_pool

                    per_target_cf_rows.append({
                        "model_key": mk,
                        "regime": regime,
                        "arm": arm,
                        "target_id": tid,
                        "task": task,
                        "d1_action": c1["action"] if c1 else "NONE",
                        "d1_nominate": str(c1["nominate"]) if c1 else "NONE",
                        "d2_action": c2["action"] if c2 else "NONE",
                        "d2_nominate": str(c2["nominate"]) if c2 else "NONE",
                        "double_restart": int(bool(c1 and c2 and c1["action"] == "restart" and c2["action"] == "restart")),
                        "explicit_null_ck2": int(ck2["explicit_null_cause"]),
                        "recorded_status": ck2["recorded_status"],
                        "recorded_pass": v_rec,
                        "cf1_null_to_best_pass": v_cf1,
                        "cf1b_null_to_latest_pass": v_cf1b,
                        "cf2_any_nonom_to_best_pass": v_cf2,
                        "cf_pool_best_pass": v_pool,
                        "fwd_evals": rep["fwd_evals_total"],
                    })

                beh_row = {
                    "model_key": mk,
                    "label": mspec["label"],
                    "provider": mspec["provider"],
                    "regime": regime,
                    "arm": arm,
                    "n_targets": n,
                    "total_calls": total_calls,
                    "invalid_calls": invalid_calls,
                    "null_d1": null_d1,
                    "null_d2": null_d2,
                    "null_both_d1_d2": null_both,
                    "double_restart": double_restart,
                    "zero_repair_episodes": no_repair_ep,
                    "ck2_no_nomination_total": ck2_nonom_total,
                    "ck2_nonom_explicit_null": ck2_nonom_explicit_null,
                    "ck2_nonom_invalid_output": ck2_nonom_invalid,
                    "ck2_nonom_private_cutoff": ck2_nonom_cutoff,
                    "ck2_nonom_other": ck2_nonom_other,
                    "ck1_overcap_time": ck1_overcap_time,
                    "ck2_overcap_time": ck2_overcap_time,
                    "ck1_overcap_status": ck1_overcap_status,
                    "ck2_overcap_status": ck2_overcap_status,
                    "calls_gt_3p579s_calib": calls_gt_calib,
                    "calls_gt_cap1": calls_gt_cap1,
                    "calls_gt_cap2": calls_gt_cap2,
                    "median_call_s": round(median(all_lats), 3) if all_lats else None,
                    "mean_fwd_evals": round(sum(fwd_evals_list) / len(fwd_evals_list), 2),
                    "d1_actions": dict(d1_actions),
                    "d2_actions": dict(d2_actions),
                }
                behavioral_rows.append(beh_row)
                arm_data[arm] = {
                    "rec": vec_rec,
                    "cf1": vec_cf1,
                    "cf1b": vec_cf1b,
                    "cf2": vec_cf2,
                    "pool": vec_pool,
                    "by_task_rec": dict(by_task_rec),
                    "by_task_cf1": dict(by_task_cf1),
                    "by_task_cf1b": dict(by_task_cf1b),
                    "by_task_cf2": dict(by_task_cf2),
                    "by_task_pool": dict(by_task_pool),
                    "mean_fwd_evals": beh_row["mean_fwd_evals"],
                    "median_call_s": beh_row["median_call_s"],
                    "behavioral": beh_row,
                }
                episode_vectors[(mk, regime, arm)] = arm_data[arm]

            # Paired Aware - Blind contrasts across all 5 nomination policies
            for variant_key, variant_label in (
                ("rec", "recorded_original"),
                ("cf1", "cf1_null_to_best_evaluated"),
                ("cf1b", "cf1b_null_to_latest_evaluated"),
                ("cf2", "cf2_any_nonom_to_best_evaluated"),
                ("pool", "cf_pool_best_evaluated"),
            ):
                st = paired_stats(arm_data["aware"][variant_key], arm_data["blind"][variant_key])
                # Also compute non-cell well-posed 40-target contrast
                noncell_idx = [i for i, tid in enumerate(target_ids) if inputs["targets"][tid]["task"] != "cell"]
                st_noncell = paired_stats(
                    [arm_data["aware"][variant_key][i] for i in noncell_idx],
                    [arm_data["blind"][variant_key][i] for i in noncell_idx],
                )
                bt_a = arm_data["aware"][f"by_task_{variant_key}"]
                bt_b = arm_data["blind"][f"by_task_{variant_key}"]
                counterfactual_rows.append({
                    "model_key": mk,
                    "label": mspec["label"],
                    "regime": regime,
                    "variant": variant_label,
                    "n": st["n"],
                    "aware_pass": st["a_pass"],
                    "aware_pct": round(100.0 * st["a_pass"] / st["n"], 1),
                    "blind_pass": st["b_pass"],
                    "blind_pct": round(100.0 * st["b_pass"] / st["n"], 1),
                    "aware_by_task": {t: bt_a.get(t, 0) for t in TASKS},
                    "blind_by_task": {t: bt_b.get(t, 0) for t in TASKS},
                    "wins": st["wins"],
                    "losses": st["losses"],
                    "gain_pp": st["gain_pp"],
                    "kl_single_model_95": st["kl_single_model_95"],
                    "kl_8row_95": st["kl_8row_95"],
                    "nw_95": st["nw_95"],
                    "mcnemar_p": st["mcnemar_p"],
                    "noncell_n": st_noncell["n"],
                    "noncell_aware_pass": st_noncell["a_pass"],
                    "noncell_blind_pass": st_noncell["b_pass"],
                    "noncell_gain_pp": st_noncell["gain_pp"],
                    "noncell_mcnemar_p": st_noncell["mcnemar_p"],
                })

    # Add Holm-Bonferroni adjustment across the 8 model x regime rows within each variant
    for variant_label in (
        "recorded_original",
        "cf1_null_to_best_evaluated",
        "cf1b_null_to_latest_evaluated",
        "cf2_any_nonom_to_best_evaluated",
        "cf_pool_best_evaluated",
    ):
        sub = [r for r in counterfactual_rows if r["variant"] == variant_label]
        adjs = holm_adjust([r["mcnemar_p"] for r in sub])
        for r, ap in zip(sub, adjs):
            r["holm_8row_p"] = round(ap, 6)
            r["mcnemar_p"] = round(r["mcnemar_p"], 6)
            r["noncell_mcnemar_p"] = round(r["noncell_mcnemar_p"], 6)

    return {
        "calibration_reserve_seconds": round(calib_s, 4),
        "replay_parity": replay_parity,
        "all_168_extension_summary": all_168_summary,
        "behavioral_rows": behavioral_rows,
        "counterfactual_rows": counterfactual_rows,
        "per_target_cf_rows": per_target_cf_rows,
        "episode_vectors": episode_vectors,
    }


# ---------------------------------------------------------------------------
# Analysis B1: Course Evidence Audit & Expensive-Solver Budget Crossover
# ---------------------------------------------------------------------------

def run_b1_analysis(
    inputs: dict[str, Any],
    target_ids: list[str],
    b4_out: dict[str, Any],
    step_curve: dict[str, Any],
    multistart_result: dict[str, Any],
) -> dict[str, Any]:
    episode_vectors = b4_out["episode_vectors"]
    noncell_idx = [i for i, tid in enumerate(target_ids) if inputs["targets"][tid]["task"] != "cell"]

    # Deterministic & frozen reference pass vectors aligned to target_ids
    ref_vectors: dict[str, list[int]] = {}
    for arm in ("numerical", "learned", "frozen_learned_inverse", "frozen_forward_surrogate", "cold_start_classical"):
        ref_vectors[arm] = [
            int(inputs["orig_ho_by_key"][(arm, tid, 2)]["status"] == "verified_pass")
            for tid in target_ids
        ]
    ref_vectors["unbounded_numerical_20step"] = [
        int(r["final_verified_pass"]) for r in step_curve["per_target"]
    ]
    ref_vectors["multistart_numerical_ceiling"] = [
        int(r["verified_pass"]) for r in multistart_result["per_target"]
    ]

    ref_summary = {}
    for name, vec in ref_vectors.items():
        by_task = {
            t: sum(vec[i] for i, tid in enumerate(target_ids) if inputs["targets"][tid]["task"] == t)
            for t in TASKS
        }
        nc_pass = sum(vec[i] for i in noncell_idx)
        ref_summary[name] = {
            "pass_count": sum(vec),
            "n": len(vec),
            "rate_pct": round(100.0 * sum(vec) / len(vec), 2),
            "by_task": by_task,
            "noncell_pass_count": nc_pass,
            "noncell_n": len(noncell_idx),
            "noncell_rate_pct": round(100.0 * nc_pass / len(noncell_idx), 2),
        }

    # Head-to-head table for all 4 models x 2 regimes vs every comparator
    h2h_rows: list[dict[str, Any]] = []
    kl_beats_num = 0
    kl_beats_learned = 0
    kl_beats_frozen_inv = 0
    kl_beats_multistart = 0
    for mspec in MODELS:
        mk = mspec["key"]
        for regime in REGIMES:
            aw = episode_vectors[(mk, regime, "aware")]["rec"]
            bl = episode_vectors[(mk, regime, "blind")]["rec"]
            comps = {
                "vs_blind": paired_stats(aw, bl),
                "vs_numerical_2step": paired_stats(aw, ref_vectors["numerical"]),
                "vs_learned_2step": paired_stats(aw, ref_vectors["learned"]),
                "vs_frozen_learned_inverse": paired_stats(aw, ref_vectors["frozen_learned_inverse"]),
                "vs_unbounded_numerical": paired_stats(aw, ref_vectors["unbounded_numerical_20step"]),
                "vs_multistart_numerical": paired_stats(aw, ref_vectors["multistart_numerical_ceiling"]),
            }
            if comps["vs_numerical_2step"]["kl_single_model_95"][0] > 0:
                kl_beats_num += 1
            if comps["vs_learned_2step"]["kl_single_model_95"][0] > 0:
                kl_beats_learned += 1
            if comps["vs_frozen_learned_inverse"]["kl_single_model_95"][0] > 0:
                kl_beats_frozen_inv += 1
            if comps["vs_multistart_numerical"]["kl_single_model_95"][0] > 0:
                kl_beats_multistart += 1

            # Non-cell well-posed 40-target breakdown
            aw_nc = [aw[i] for i in noncell_idx]
            num_nc = [ref_vectors["numerical"][i] for i in noncell_idx]
            ms_nc = [ref_vectors["multistart_numerical_ceiling"][i] for i in noncell_idx]
            h2h_rows.append({
                "model_key": mk,
                "label": mspec["label"],
                "regime": regime,
                "aware_pass": sum(aw),
                "n": len(aw),
                "aware_pct": round(100.0 * sum(aw) / len(aw), 2),
                "aware_by_task": episode_vectors[(mk, regime, "aware")]["by_task_rec"],
                "aware_noncell_pass": sum(aw_nc),
                "aware_noncell_pct": round(100.0 * sum(aw_nc) / len(aw_nc), 2),
                "mean_fwd_evals": episode_vectors[(mk, regime, "aware")]["mean_fwd_evals"],
                "median_call_s": episode_vectors[(mk, regime, "aware")]["median_call_s"],
                "comparisons": comps,
                "noncell_vs_numerical_2step": paired_stats(aw_nc, num_nc),
                "noncell_vs_multistart": paired_stats(aw_nc, ms_nc),
            })

    # Expensive-solver wall-time-matched crossover projection (zero LLM calls):
    # Suppose each forward evaluation costs t_fwd seconds (from 0.001 s micro-solver up to 60 s CFD/FEA).
    # For each decoupled aware model (which runs on average `n_fwd_agent` forward evals + 2 LLM calls of median `t_llm`),
    # an equal-wall-time zero-latency `numerical_policy` receives budget:
    #   N_fwd_num(t_fwd) = n_fwd_agent_i + floor(2 * t_llm / t_fwd)
    # Using our exact `step_curve` trajectory (mapping each target's forward-eval count -> verified pass),
    # compute exact verified pass rate of `numerical_policy` at the SAME wall-time budget for every t_fwd!
    t_fwd_grid = [0.001, 0.01, 0.1, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0]
    crossover_rows: list[dict[str, Any]] = []

    # Build per-target lookup of (fwd_evals -> verified_pass) for unmodified numerical_policy
    num_curve_by_tid = {r["target_id"]: r["steps"] for r in step_curve["per_target"]}

    def num_pass_at_eval_budget(tid: str, max_evals: int) -> int:
        steps = num_curve_by_tid[tid]
        # Highest step whose cumulative fwd_evals <= max_evals (step 0 = g0 only if max_evals < step1)
        best_p = 0
        for s in steps:
            if s["fwd_evals"] <= max_evals:
                best_p = int(s["verified_pass"])
            else:
                break
        return best_p

    # Per-target aware forward eval counts from decoupled replay
    dec_fwd_by_model: dict[str, dict[str, int]] = {}
    for mspec in MODELS:
        mk = mspec["key"]
        dec_fwd_by_model[mk] = {
            r["target_id"]: int(r["fwd_evals"])
            for r in b4_out["per_target_cf_rows"]
            if r["model_key"] == mk and r["regime"] == "decoupled" and r["arm"] == "aware"
        }

    # Use headline all-call medians from multi_model_summary.json for exact consistency with manuscript
    mm_summary = json.loads((WORK_DIR / "multi_model_summary.json").read_text(encoding="utf-8"))
    med_call_by_model = {m["model_key"]: float(m["median_call_seconds"]) for m in mm_summary["models"]}

    for mspec in MODELS:
        mk = mspec["key"]
        t_llm = med_call_by_model[mk]
        aw_dec = episode_vectors[(mk, "decoupled", "aware")]["rec"]
        aw_pass = sum(aw_dec)
        mean_fwd_ag = episode_vectors[(mk, "decoupled", "aware")]["mean_fwd_evals"]
        for t_fwd in t_fwd_grid:
            extra_evals = int(math.floor((2.0 * t_llm) / t_fwd))
            num_passes = []
            for tid in target_ids:
                ag_evals = dec_fwd_by_model[mk][tid]
                num_passes.append(num_pass_at_eval_budget(tid, ag_evals + extra_evals))
            st = paired_stats(aw_dec, num_passes)
            # LLM wall-time share of total episode time (2 calls + mean_fwd_ag forward + 2 checker solver-equivs)
            tot_t = 2.0 * t_llm + (mean_fwd_ag + 2.0) * t_fwd
            llm_share_pct = 100.0 * (2.0 * t_llm) / tot_t
            crossover_rows.append({
                "model_key": mk,
                "label": mspec["label"],
                "t_fwd_s": t_fwd,
                "model_median_call_s": t_llm,
                "llm_wall_share_pct": round(llm_share_pct, 2),
                "extra_fwd_evals_for_numerical": extra_evals,
                "aware_decoupled_pass": aw_pass,
                "numerical_matched_walltime_pass": sum(num_passes),
                "n": len(target_ids),
                "gain_aware_minus_num_pp": st["gain_pp"],
                "wins": st["wins"],
                "losses": st["losses"],
                "mcnemar_p": round(st["mcnemar_p"], 6),
                "nw_95_lo": st["nw_95"][0],
                "nw_95_hi": st["nw_95"][1],
            })

    return {
        "reference_arms": ref_summary,
        "head_to_head_rows": h2h_rows,
        "simultaneous_kl_superiority_counts": {
            "total_model_regime_rows": len(h2h_rows),
            "beats_numerical_2step": kl_beats_num,
            "beats_learned_2step": kl_beats_learned,
            "beats_frozen_learned_inverse": kl_beats_frozen_inv,
            "beats_multistart_numerical": kl_beats_multistart,
        },
        "numerical_step_curve": step_curve["by_step"],
        "expensive_solver_crossover": crossover_rows,
        "new_expensive_solver_experiment_status": {
            "executed": False,
            "reason": (
                "Cannot execute brand-new 10-60 s/solve forward-solver LLM benchmark under revision rules: "
                "(1) replacing the registered micro-solvers with new multi-second CFD/FEA solvers modifies the fixed "
                "evaluation protocol and benchmark suite, which requires explicit author/course approval; "
                "(2) evaluating 60 held-out targets x 2 arms x 2 decisions requires 240 live LLM calls per model "
                "(960 calls across 4 models), exceeding the 50-call unapproved batch limit. "
                "Instead, all deterministic head-to-head audits and exact forward-eval/wall-time crossover curves "
                "are computed on the registered 60-target benchmark to support the author/course reframing decision."
            ),
            "estimated_llm_calls_if_new_benchmark_approved": {
                "single_model_canonical": 240,
                "four_models_canonical": 960,
            },
        },
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic AEI revision analyses for B1, B3, B4.")
    parser.add_argument("--mode", choices=("subset", "full"), default="full")
    args = parser.parse_args()

    t_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1):
        inputs = load_all_inputs()
        target_ids = select_target_ids(inputs, args.mode)
        physics = Physics(inputs["config"], RESULTS_DIR / "_tmp_phys")

        print(f"[revision] mode={args.mode}, n_targets={len(target_ids)}")
        t0 = time.perf_counter()
        step_curve = run_numerical_step_curve(inputs, physics, target_ids, max_steps=20)
        print(f"[revision] numerical step curve done in {time.perf_counter() - t0:.2f}s")

        t0 = time.perf_counter()
        # Use 1.0x exact higher cap in full mode; 0.25x cap in subset screening for fast verification
        cap_scale = 1.0 if args.mode == "full" else 0.25
        multistart = run_time_matched_multistart_numerical(inputs, physics, target_ids, cap_scale=cap_scale)
        print(f"[revision] multi-start numerical ({multistart['summary']['overall_pass']}/{len(target_ids)}) done in {time.perf_counter() - t0:.2f}s")

        t0 = time.perf_counter()
        b3_out = run_b3_analysis(inputs, physics, target_ids, multistart)
        print(f"[revision] B3 rib-cell audit done in {time.perf_counter() - t0:.2f}s")

        t0 = time.perf_counter()
        b4_out = run_b4_analysis(inputs, physics, target_ids)
        print(
            f"[revision] B4 abstention/counterfactual audit done in {time.perf_counter() - t0:.2f}s "
            f"(replay parity {b4_out['replay_parity']['matches']}/{b4_out['replay_parity']['checks']})"
        )
        assert b4_out["replay_parity"]["matches"] == b4_out["replay_parity"]["checks"], (
            f"Replay parity mismatch: {b4_out['replay_parity']}"
        )
        if args.mode == "full":
            mm_ref = json.loads((WORK_DIR / "multi_model_summary.json").read_text(encoding="utf-8"))
            ref_lookup = {(r["model_key"], r["regime"]): (r["aware_pass"], r["blind_pass"]) for r in mm_ref["summary_rows"]}
            for r in b4_out["counterfactual_rows"]:
                if r["variant"] == "recorded_original":
                    exp = ref_lookup[(r["model_key"], r["regime"])]
                    got = (r["aware_pass"], r["blind_pass"])
                    assert got == exp, f"Summary mismatch for {(r['model_key'], r['regime'])}: got {got} != expected {exp}"
            print("[revision] Verified 8/8 exact match with multi_model_summary.json")

        t0 = time.perf_counter()
        b1_out = run_b1_analysis(inputs, target_ids, b4_out, step_curve, multistart)
        print(f"[revision] B1 head-to-head & crossover audit done in {time.perf_counter() - t0:.2f}s")

    # Build contract-compliant subset.json or full.json + revision.json
    # Headline problem metrics from the original strict primary arm (GPT-6.1-Sol aware, ck2)
    sol_strict_aware = b4_out["episode_vectors"][("gpt61_sol_high", "strict", "aware")]
    sol_strict_blind = b4_out["episode_vectors"][("gpt61_sol_high", "strict", "blind")]
    n_t = len(target_ids)
    vh_rate = sum(sol_strict_aware["rec"]) / n_t
    gain_vs_blind = (sum(sol_strict_aware["rec"]) - sum(sol_strict_blind["rec"])) / n_t
    num_vec = [int(inputs["orig_ho_by_key"][("numerical", tid, 2)]["status"] == "verified_pass") for tid in target_ids]
    gain_vs_num = (sum(sol_strict_aware["rec"]) - sum(num_vec)) / n_t
    # Decision failure & timeout / cap-exhaustion rate on primary strict aware arm
    sol_beh = sol_strict_aware["behavioral"]
    fail_or_overcap_rate = (sol_beh["ck2_overcap_status"] + sol_beh["ck2_no_nomination_total"]) / n_t

    per_dataset_metrics = {}
    for task in TASKS:
        t_idx = [i for i, tid in enumerate(target_ids) if inputs["targets"][tid]["task"] == task]
        nt = len(t_idx)
        aw_t = sum(sol_strict_aware["rec"][i] for i in t_idx)
        bl_t = sum(sol_strict_blind["rec"][i] for i in t_idx)
        nm_t = sum(num_vec[i] for i in t_idx)
        # Task-specific failure/overcap rate
        t_over_or_nonom = sum(
            1 for tid in target_ids
            if inputs["targets"][tid]["task"] == task
            and inputs["orig_ho_by_key"][("aware", tid, 2)]["status"] in ("over_cap_handoff", "no_nomination")
        )
        per_dataset_metrics[task] = {
            "verified_handoff_rate": round(aw_t / nt, 4),
            "paired_verified_handoff_gain": round((aw_t - nm_t) / nt, 4),
            "paired_verified_handoff_gain_vs_masked": round((aw_t - bl_t) / nt, 4),
            "decision_failure_and_timeout_rate": round(t_over_or_nonom / nt, 4),
        }

    contract_payload = {
        "metrics": {
            "verified_handoff_rate": round(vh_rate, 4),
            "paired_verified_handoff_gain": round(gain_vs_num, 4),
            "decision_failure_and_timeout_rate": round(fail_or_overcap_rate, 4),
        },
        "per_dataset": per_dataset_metrics,
        "comparators": {
            "numerical_2step": {
                "metrics": {
                    "verified_handoff_rate": round(sum(num_vec) / n_t, 4),
                    "paired_verified_handoff_gain": 0.0,
                    "decision_failure_and_timeout_rate": 0.0,
                },
                "notes": "Registered 2-step numerical trust-region controller.",
            },
            "multistart_numerical_ceiling": {
                "metrics": {
                    "verified_handoff_rate": round(multistart["summary"]["overall_pass"] / n_t, 4),
                    "paired_verified_handoff_gain": round((multistart["summary"]["overall_pass"] - sum(num_vec)) / n_t, 4),
                    "decision_failure_and_timeout_rate": 0.0,
                },
                "notes": "Deterministic time-matched multi-start numerical ceiling inside higher cap.",
            },
            "gpt6_astra_medium_decoupled_aware": {
                "metrics": {
                    "verified_handoff_rate": round(sum(b4_out["episode_vectors"][("gpt6_astra_medium", "decoupled", "aware")]["rec"]) / n_t, 4),
                    "paired_verified_handoff_gain": round((sum(b4_out["episode_vectors"][("gpt6_astra_medium", "decoupled", "aware")]["rec"]) - sum(num_vec)) / n_t, 4),
                    "decision_failure_and_timeout_rate": 0.0,
                },
                "notes": "Best tested LLM agent configuration (latency-decoupled 2-decision regime).",
            },
        },
        "notes": (
            f"Deterministic revision analysis ({args.mode} mode, n={n_t} targets, zero LLM calls, "
            f"elapsed={time.perf_counter() - t_all:.1f}s). Primary metrics reflect registered GPT-6.1-Sol "
            f"strict higher-cap aware arm vs numerical comparator (aware-vs-masked gain={100*gain_vs_blind:+.2f} pp)."
        ),
    }

    if args.mode == "subset":
        write_json(RESULTS_DIR / "subset.json", contract_payload)
        print(f"[revision] Wrote {RESULTS_DIR / 'subset.json'} (full outputs untouched).")
        return

    # Full mode: write full.json, revision.json, and all detailed figure/table artifacts
    write_json(RESULTS_DIR / "full.json", contract_payload)

    # Save raw figure-ready artifacts
    write_json(RESULTS_DIR / "b1_head_to_head_evidence.json", b1_out)
    b1_csv_rows = []
    for row in b1_out["head_to_head_rows"]:
        c = row["comparisons"]
        b1_csv_rows.append({
            "model_key": row["model_key"],
            "label": row["label"],
            "regime": row["regime"],
            "aware_pass": row["aware_pass"],
            "aware_pct": row["aware_pct"],
            "aware_airfoil": row["aware_by_task"].get("airfoil", 0),
            "aware_cell": row["aware_by_task"].get("cell", 0),
            "aware_linkage": row["aware_by_task"].get("linkage", 0),
            "aware_noncell_40": row["aware_noncell_pass"],
            "aware_noncell_pct": row["aware_noncell_pct"],
            "vs_blind_pp": c["vs_blind"]["gain_pp"],
            "vs_blind_kl12_lo": c["vs_blind"]["kl_single_model_95"][0],
            "vs_blind_kl12_hi": c["vs_blind"]["kl_single_model_95"][1],
            "vs_num_pp": c["vs_numerical_2step"]["gain_pp"],
            "vs_num_kl12_lo": c["vs_numerical_2step"]["kl_single_model_95"][0],
            "vs_num_kl12_hi": c["vs_numerical_2step"]["kl_single_model_95"][1],
            "vs_num_mcnemar_p": round(c["vs_numerical_2step"]["mcnemar_p"], 6),
            "vs_frozen_inv_pp": c["vs_frozen_learned_inverse"]["gain_pp"],
            "vs_multistart_pp": c["vs_multistart_numerical"]["gain_pp"],
            "vs_multistart_kl12_lo": c["vs_multistart_numerical"]["kl_single_model_95"][0],
            "vs_multistart_kl12_hi": c["vs_multistart_numerical"]["kl_single_model_95"][1],
            "vs_multistart_mcnemar_p": round(c["vs_multistart_numerical"]["mcnemar_p"], 6),
        })
    write_csv(RESULTS_DIR / "b1_head_to_head_evidence.csv", b1_csv_rows)
    write_csv(RESULTS_DIR / "b1_solver_budget_crossover.csv", b1_out["expensive_solver_crossover"])
    write_csv(RESULTS_DIR / "b1_numerical_step_curve.csv", [
        {
            "step": s["step"],
            "pass_count": s["pass_count"],
            "rate_pct": s["rate_pct"],
            "airfoil": s["by_task"]["airfoil"],
            "cell": s["by_task"]["cell"],
            "linkage": s["by_task"]["linkage"],
            "median_fwd_evals": s["median_fwd_evals"],
        }
        for s in b1_out["numerical_step_curve"]
    ])

    write_json(RESULTS_DIR / "b3_rib_cell_diagnostics.json", b3_out)
    write_csv(RESULTS_DIR / "b3_rib_cell_per_target.csv", b3_out["per_target"])
    write_csv(RESULTS_DIR / "b3_probe_step_sensitivity.csv", b3_out["probe_step_sensitivity"])
    write_csv(RESULTS_DIR / "b3_raster_resolution_sensitivity.csv", b3_out["raster_resolution_sensitivity"])

    # Clean B4 JSON without huge internal episode_vectors duplicate
    b4_json = {k: v for k, v in b4_out.items() if k not in ("episode_vectors", "per_target_cf_rows")}
    write_json(RESULTS_DIR / "b4_abstention_and_counterfactuals.json", b4_json)
    write_csv(RESULTS_DIR / "b4_abstention_restart_audit.csv", [
        {k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()}
        for r in b4_out["behavioral_rows"]
    ])
    write_csv(RESULTS_DIR / "b4_counterfactual_fallback.csv", [
        {
            "model_key": r["model_key"],
            "label": r["label"],
            "regime": r["regime"],
            "variant": r["variant"],
            "aware_pass": r["aware_pass"],
            "aware_pct": r["aware_pct"],
            "blind_pass": r["blind_pass"],
            "blind_pct": r["blind_pct"],
            "aware_a_c_l": f"{r['aware_by_task']['airfoil']}/{r['aware_by_task']['cell']}/{r['aware_by_task']['linkage']}",
            "blind_a_c_l": f"{r['blind_by_task']['airfoil']}/{r['blind_by_task']['cell']}/{r['blind_by_task']['linkage']}",
            "wins": r["wins"],
            "losses": r["losses"],
            "gain_pp": r["gain_pp"],
            "kl_12_lo": r["kl_single_model_95"][0],
            "kl_12_hi": r["kl_single_model_95"][1],
            "kl_96_lo": r["kl_8row_95"][0],
            "kl_96_hi": r["kl_8row_95"][1],
            "nw_lo": r["nw_95"][0],
            "nw_hi": r["nw_95"][1],
            "mcnemar_p": r["mcnemar_p"],
            "holm_8row_p": r["holm_8row_p"],
            "noncell_aware": r["noncell_aware_pass"],
            "noncell_blind": r["noncell_blind_pass"],
            "noncell_gain_pp": r["noncell_gain_pp"],
        }
        for r in b4_out["counterfactual_rows"]
    ])
    write_csv(RESULTS_DIR / "b4_per_target_counterfactuals.csv", b4_out["per_target_cf_rows"])

    # Structured results/revision.json with exact required schema: {"<item id>": {"metrics": ..., "per_dataset": ..., "notes": ...}}
    sonnet_dec_rec = next(
        r for r in b4_out["counterfactual_rows"]
        if r["model_key"] == "claude_sonnet_5_5_high" and r["regime"] == "decoupled" and r["variant"] == "recorded_original"
    )
    sonnet_dec_cf1 = next(
        r for r in b4_out["counterfactual_rows"]
        if r["model_key"] == "claude_sonnet_5_5_high" and r["regime"] == "decoupled" and r["variant"] == "cf1_null_to_best_evaluated"
    )
    sonnet_dec_cf1b = next(
        r for r in b4_out["counterfactual_rows"]
        if r["model_key"] == "claude_sonnet_5_5_high" and r["regime"] == "decoupled" and r["variant"] == "cf1b_null_to_latest_evaluated"
    )
    sonnet_str_rec = next(
        r for r in b4_out["counterfactual_rows"]
        if r["model_key"] == "claude_sonnet_5_5_high" and r["regime"] == "strict" and r["variant"] == "recorded_original"
    )
    sonnet_str_cf1 = next(
        r for r in b4_out["counterfactual_rows"]
        if r["model_key"] == "claude_sonnet_5_5_high" and r["regime"] == "strict" and r["variant"] == "cf1_null_to_best_evaluated"
    )
    opus_dec_cf2 = next(
        r for r in b4_out["counterfactual_rows"]
        if r["model_key"] == "claude_opus_5_5_high" and r["regime"] == "decoupled" and r["variant"] == "cf2_any_nonom_to_best_evaluated"
    )

    astra_dec_10s = next(
        r for r in b1_out["expensive_solver_crossover"]
        if r["model_key"] == "gpt6_astra_medium" and r["t_fwd_s"] == 10.0
    )
    sol_dec_10s = next(
        r for r in b1_out["expensive_solver_crossover"]
        if r["model_key"] == "gpt61_sol_high" and r["t_fwd_s"] == 10.0
    )

    revision_json = {
        "B1": {
            "metrics": {
                "simultaneous_kl_rows_beating_numerical_2step": b1_out["simultaneous_kl_superiority_counts"]["beats_numerical_2step"],
                "simultaneous_kl_rows_beating_learned_2step": b1_out["simultaneous_kl_superiority_counts"]["beats_learned_2step"],
                "simultaneous_kl_rows_beating_frozen_learned_inverse": b1_out["simultaneous_kl_superiority_counts"]["beats_frozen_learned_inverse"],
                "simultaneous_kl_rows_beating_multistart_numerical": b1_out["simultaneous_kl_superiority_counts"]["beats_multistart_numerical"],
                "total_model_regime_rows": b1_out["simultaneous_kl_superiority_counts"]["total_model_regime_rows"],
                "primary_gpt61_strict_aware_pass_of_60": b1_out["head_to_head_rows"][0]["aware_pass"],
                "numerical_2step_pass_of_60": b1_out["reference_arms"]["numerical"]["pass_count"],
                "learned_2step_pass_of_60": b1_out["reference_arms"]["learned"]["pass_count"],
                "frozen_learned_inverse_pass_of_60": b1_out["reference_arms"]["frozen_learned_inverse"]["pass_count"],
                "unbounded_numerical_20step_pass_of_60": b1_out["reference_arms"]["unbounded_numerical_20step"]["pass_count"],
                "multistart_numerical_ceiling_pass_of_60": b1_out["reference_arms"]["multistart_numerical_ceiling"]["pass_count"],
                "best_agent_gpt6_astra_decoupled_pass_of_60": b1_out["head_to_head_rows"][3]["aware_pass"],
                "astra_decoupled_vs_matched_walltime_numerical_at_10s_fwd_pp": astra_dec_10s["gain_aware_minus_num_pp"],
                "sol61_decoupled_vs_matched_walltime_numerical_at_10s_fwd_pp": sol_dec_10s["gain_aware_minus_num_pp"],
            },
            "per_dataset": {
                task: {
                    "numerical_2step_pass_of_20": b1_out["reference_arms"]["numerical"]["by_task"][task],
                    "learned_2step_pass_of_20": b1_out["reference_arms"]["learned"]["by_task"][task],
                    "frozen_learned_inverse_pass_of_20": b1_out["reference_arms"]["frozen_learned_inverse"]["by_task"][task],
                    "unbounded_numerical_20step_pass_of_20": b1_out["reference_arms"]["unbounded_numerical_20step"]["by_task"][task],
                    "multistart_numerical_ceiling_pass_of_20": b1_out["reference_arms"]["multistart_numerical_ceiling"]["by_task"][task],
                    "gpt61_strict_aware_pass_of_20": b1_out["head_to_head_rows"][0]["aware_by_task"][task],
                    "gpt6_astra_decoupled_aware_pass_of_20": b1_out["head_to_head_rows"][3]["aware_by_task"][task],
                }
                for task in TASKS
            },
            "notes": (
                "Course/framing blocker B1 requires an explicit author/course decision. "
                "New experiments on genuinely expensive 10-60 s/solve forward solvers were NOT executed because "
                "(i) replacing the registered micro-solvers modifies the fixed evaluation protocol and benchmark suite, "
                "and (ii) evaluating 60 targets x 2 arms x 2 decisions requires 240 live LLM calls per model (960 across 4 models), "
                "exceeding the 50-call unapproved batch limit. "
                "Instead, deterministic zero-LLM-call analysis on the registered 60-target benchmark confirms: "
                "0/8 model x regime rows beat any deterministic/frozen incumbent under simultaneous Bernoulli-KL 95% bounds; "
                "unmodified numerical_policy without the 2-step cap reaches "
                f"{b1_out['reference_arms']['unbounded_numerical_20step']['pass_count']}/60 "
                f"({b1_out['reference_arms']['unbounded_numerical_20step']['noncell_pass_count']}/40 non-cell) "
                "and time-matched multi-start numerical reaches "
                f"{b1_out['reference_arms']['multistart_numerical_ceiling']['pass_count']}/60 "
                f"({b1_out['reference_arms']['multistart_numerical_ceiling']['noncell_pass_count']}/40 non-cell, 100% on airfoils+linkages in <0.1 s), "
                "exceeding every tested LLM agent even in the latency-decoupled regime (best: GPT-6-Astra 38/60, 36/40 non-cell). "
                "Under simulated expensive forward-solve scaling (t_fwd = 10 s/solve, where 2-call LLM overhead yields 0 extra forward evals for Astra "
                f"and 1 for Sol), matched-wall-time numerical_policy matches/ties or trails only modestly "
                f"(Astra decoupled {astra_dec_10s['aware_decoupled_pass']}/60 vs matched-wall-time numerical {astra_dec_10s['numerical_matched_walltime_pass']}/60, "
                f"{astra_dec_10s['gain_aware_minus_num_pp']:+.1f} pp, McNemar p={astra_dec_10s['mcnemar_p']}). "
                "The empirical evidence strongly supports reframing the manuscript as an empirical diagnostic evaluation study "
                "matching AEI evaluation precedents. Full tables saved to results/b1_head_to_head_evidence.{json,csv} "
                "and results/b1_solver_budget_crossover.csv."
            ),
        },
        "B3": {
            "metrics": {
                "cell_probe_delta_width": b3_out["geometry_quantization"]["delta_width"],
                "cell_pixel_pitch_hv": b3_out["geometry_quantization"]["pixel_pitch_hv"],
                "cell_pitch_over_delta_w_hv": b3_out["geometry_quantization"]["pitch_over_delta_w_hv"],
                "cell_symmetric_transition_spacing_over_delta_w_hv": b3_out["geometry_quantization"]["transition_spacing_over_delta_w_hv"],
                "g0_zero_probe_rate_pct": b3_out["g0_probes"]["zero_probe_rate_pct"],
                "g0_zero_hv_probe_rate_pct": b3_out["g0_probes"]["zero_hv_rate_pct"],
                "g0_zero_diag_probe_rate_pct": b3_out["g0_probes"]["zero_diag_rate_pct"],
                "g0_full_rank3_rate_pct": b3_out["g0_probes"]["full_rank3_rate_pct"],
                "g0_cond_exceeds_1e4_of_20": b3_out["g0_probes"]["cond_exceeds_1e4_count"],
                "g0_median_raster_vs_mesh": b3_out["g0_probes"]["median_raster_vs_mesh"],
                "g0_exceeds_0p010_tol_of_20": b3_out["g0_probes"]["exceeds_0p010_tol_count"],
                "g0_median_verifier_guard": b3_out["g0_probes"]["median_guard"],
                "g0_g1_combined_zero_probe_rate_pct": b3_out["g0_and_g1_combined_probes"]["zero_probe_rate_pct"],
                "exact_truth_forward_pass_of_20": b3_out["exact_ground_truth_witnesses"]["forward_pass_count"],
                "exact_truth_false_reject_of_20": b3_out["exact_ground_truth_witnesses"]["false_reject_count"],
                "exact_truth_median_fwd_residual": b3_out["exact_ground_truth_witnesses"]["median_fwd_res_at_truth"],
                "exact_truth_median_raster_vs_mesh": b3_out["exact_ground_truth_witnesses"]["median_raster_vs_mesh"],
                "multistart_verified_pass_of_20": b3_out["multistart_numerical_audit"]["verified_pass_count"],
                "multistart_fwd_le_1_of_20": b3_out["multistart_numerical_audit"]["fwd_res_le_1_count"],
                "multistart_fwd_le_1_but_ver_fail": b3_out["multistart_numerical_audit"]["fwd_res_le_1_but_ver_fail_count"],
                "multistart_fwd_gt_1_but_ver_pass": b3_out["multistart_numerical_audit"]["fwd_res_gt_1_but_ver_pass_count"],
            },
            "per_dataset": {
                task: b3_out["cross_domain_forward_vs_verifier_gap"][task]
                for task in TASKS
            },
            "notes": (
                "Complete 20-target (target-021..040) rib-cell discretization & probe pathology diagnosis completed "
                "with zero LLM calls and no protocol changes. Mechanism: (1) On the 52x52 binary raster, strip-width "
                "perturbation delta_w = 0.04 * 0.085 = 0.0034 is 5.66x smaller than the horizontal/vertical pixel pitch "
                "(1/52 = 0.01923) and 11.31x smaller than the symmetric two-row transition spacing (2/52 = 0.03846), "
                "collapsing the continuous [0.035, 0.120] H/V width interval to just 3 discrete pixel-thickness plateaus "
                "(2, 4, or 6 pixels). Consequently, "
                f"{b3_out['g0_probes']['zero_probes']}/{b3_out['g0_probes']['total_probes']} "
                f"({b3_out['g0_probes']['zero_probe_rate_pct']}%) of g0 probes "
                f"({b3_out['g0_probes']['zero_hv_rate_pct']}% H/V, {b3_out['g0_probes']['zero_diag_rate_pct']}% diag) "
                f"and {b3_out['g0_and_g1_combined_probes']['zero_probes']}/{b3_out['g0_and_g1_combined_probes']['total_probes']} "
                f"({b3_out['g0_and_g1_combined_probes']['zero_probe_rate_pct']}%) of g0+g1 probes produce exact zero change, "
                f"yielding 0/20 full-rank-3 Jacobians at g0 and {b3_out['g0_probes']['cond_exceeds_1e4_count']}/20 "
                "exceeding maximum_condition=10000. "
                "(2) Forward-to-verifier discretization mismatch |y_raster(52) - y_mesh(42)| has median "
                f"{b3_out['g0_probes']['median_raster_vs_mesh']:.4f} at g0 (exceeding the entire 0.010 tolerance on "
                f"{b3_out['g0_probes']['exceeds_0p010_tol_of_20'] if 'exceeds_0p010_tol_of_20' in b3_out['g0_probes'] else b3_out['g0_probes']['exceeds_0p010_tol_count']}/20 targets), "
                f"while the cut-cell refinement guard |y_mesh(42) - y_mesh(24)| is well-behaved (median {b3_out['g0_probes']['median_guard']:.5f}). "
                "(3) Crucially, even at the exact ground-truth witness geometries from witnesses.jsonl, the 52x52 raster forward solver "
                f"falsely rejects {b3_out['exact_ground_truth_witnesses']['false_reject_count']}/20 "
                f"({b3_out['exact_ground_truth_witnesses']['false_reject_pct']}%) true solutions as forward failures (max_res > 1.0; "
                f"median {b3_out['exact_ground_truth_witnesses']['median_fwd_res_at_truth']:.3f}), compared to 0/20 false rejections on "
                "airfoils (median normalized gap "
                f"{b3_out['cross_domain_forward_vs_verifier_gap']['airfoil']['truth_median_norm_gap']:.4f}) and linkages "
                f"({b3_out['cross_domain_forward_vs_verifier_gap']['linkage']['truth_median_norm_gap']:.4f}). "
                "Full per-target table and sensitivity sweeps saved to results/b3_rib_cell_diagnostics.json, "
                "results/b3_rib_cell_per_target.csv, results/b3_probe_step_sensitivity.csv, and results/b3_raster_resolution_sensitivity.csv."
            ),
        },
        "B4": {
            "metrics": {
                "replay_parity_matches": b4_out["replay_parity"]["matches"],
                "replay_parity_checks": b4_out["replay_parity"]["checks"],
                "sonnet_blind_null_d1_of_60": next(r["null_d1"] for r in b4_out["behavioral_rows"] if r["model_key"] == "claude_sonnet_5_5_high" and r["regime"] == "decoupled" and r["arm"] == "blind"),
                "sonnet_blind_null_d2_of_60": next(r["null_d2"] for r in b4_out["behavioral_rows"] if r["model_key"] == "claude_sonnet_5_5_high" and r["regime"] == "decoupled" and r["arm"] == "blind"),
                "astra_blind_double_restart_of_60": next(r["double_restart"] for r in b4_out["behavioral_rows"] if r["model_key"] == "gpt6_astra_medium" and r["regime"] == "decoupled" and r["arm"] == "blind"),
                "sol61_decoupled_blind_double_restart_of_60": next(r["double_restart"] for r in b4_out["behavioral_rows"] if r["model_key"] == "gpt61_sol_high" and r["regime"] == "decoupled" and r["arm"] == "blind"),
                "sonnet_blind_double_restart_of_60": next(r["double_restart"] for r in b4_out["behavioral_rows"] if r["model_key"] == "claude_sonnet_5_5_high" and r["regime"] == "decoupled" and r["arm"] == "blind"),
                "opus_blind_all168_invalid_calls": b4_out["all_168_extension_summary"]["claude_opus_5_5_high"]["blind"]["invalid_calls"],
                "opus_blind_all168_total_calls": b4_out["all_168_extension_summary"]["claude_opus_5_5_high"]["blind"]["total_calls"],
                "sol61_strict_aware_ck1_overcap_time_of_60": next(r["ck1_overcap_time"] for r in b4_out["behavioral_rows"] if r["model_key"] == "gpt61_sol_high" and r["regime"] == "strict" and r["arm"] == "aware"),
                "sol61_strict_aware_ck2_overcap_time_of_60": next(r["ck2_overcap_time"] for r in b4_out["behavioral_rows"] if r["model_key"] == "gpt61_sol_high" and r["regime"] == "strict" and r["arm"] == "aware"),
                "sonnet_dec_recorded_gain_pp": sonnet_dec_rec["gain_pp"],
                "sonnet_dec_recorded_kl96_lo": sonnet_dec_rec["kl_8row_95"][0],
                "sonnet_dec_cf1_null_to_best_gain_pp": sonnet_dec_cf1["gain_pp"],
                "sonnet_dec_cf1_null_to_best_kl96_lo": sonnet_dec_cf1["kl_8row_95"][0],
                "sonnet_dec_cf1_null_to_best_mcnemar_p": sonnet_dec_cf1["mcnemar_p"],
                "sonnet_dec_cf1b_null_to_latest_gain_pp": sonnet_dec_cf1b["gain_pp"],
                "sonnet_dec_cf1b_null_to_latest_kl96_lo": sonnet_dec_cf1b["kl_8row_95"][0],
                "sonnet_str_recorded_gain_pp": sonnet_str_rec["gain_pp"],
                "sonnet_str_cf1_null_to_best_gain_pp": sonnet_str_cf1["gain_pp"],
                "opus_dec_cf2_any_nonom_to_best_gain_pp": opus_dec_cf2["gain_pp"],
                "opus_dec_cf2_any_nonom_to_best_mcnemar_p": opus_dec_cf2["mcnemar_p"],
            },
            "per_dataset": {
                task: {
                    "sonnet_dec_aware_recorded": sonnet_dec_rec["aware_by_task"][task],
                    "sonnet_dec_blind_recorded": sonnet_dec_rec["blind_by_task"][task],
                    "sonnet_dec_aware_cf1_null_to_best": sonnet_dec_cf1["aware_by_task"][task],
                    "sonnet_dec_blind_cf1_null_to_best": sonnet_dec_cf1["blind_by_task"][task],
                    "sonnet_dec_blind_cf1b_null_to_latest": sonnet_dec_cf1b["blind_by_task"][task],
                }
                for task in TASKS
            },
            "notes": (
                "Exact trace reanalysis and deterministic counterfactual fallback sensitivity completed across all 4 models x 2 arms x 2 regimes "
                f"(bit-for-bit replay parity: {b4_out['replay_parity']['matches']}/{b4_out['replay_parity']['checks']} non-null handoffs). "
                "Key behavioral confounds quantified: "
                "(1) Explicit `nominate: null` abstentions: masked Claude Sonnet 5.5 had 0 invalid replies and 0 timeouts yet output `nominate: null` "
                "on 53/60 canonical targets at D1 and 53/60 at D2 (47/60 at both; 57/60 ck2 no_nomination in strict, 53/60 in decoupled). "
                "(2) Repeated-restart no-ops (`restart` at D1 and `restart` again at D2, which executes zero new forward solves): "
                "masked GPT-6-Astra 59/60, masked GPT-6.1-Sol decoupled 58/60 (39/60 strict), masked Claude Sonnet 5.5 31/60, masked Claude Opus 5.5 2/60; "
                "0/60 across all 4 aware arms. "
                "(3) Invalid JSON replies: masked Claude Opus 5.5 had 43/166 across all 168 episodes (33/119 canonical) vs 0/145 aware. "
                "(4) Single-sample (3.579 s) cap miscalibration: GPT-6.1-Sol strict aware overran lower cap on 57/60 targets and higher cap on 34/60 targets "
                "(blind: 30/60 lower, 37/60 higher). "
                "(5) Counterfactual fallback isolating abstention from design quality: replacing explicit `nominate: null` with the best evaluated candidate "
                f"(CF1) collapses Claude Sonnet 5.5 decoupled aware-vs-masked gain from {sonnet_dec_rec['gain_pp']:+.1f} pp "
                f"(8-row KL 95% CI [{sonnet_dec_rec['kl_8row_95'][0]:+.1f}, {sonnet_dec_rec['kl_8row_95'][1]:+.1f}]) to "
                f"{sonnet_dec_cf1['gain_pp']:+.1f} pp (blind jumps {sonnet_dec_rec['blind_pass']}/60 -> {sonnet_dec_cf1['blind_pass']}/60; "
                f"aware {sonnet_dec_rec['aware_pass']}/60 -> {sonnet_dec_cf1['aware_pass']}/60; "
                f"8-row KL [{sonnet_dec_cf1['kl_8row_95'][0]:+.1f}, {sonnet_dec_cf1['kl_8row_95'][1]:+.1f}], McNemar p={sonnet_dec_cf1['mcnemar_p']}); "
                "even under diagnostic-free latest-evaluated fallback (CF1b, zero residual leakage into blind arm), Sonnet decoupled blind jumps "
                f"{sonnet_dec_rec['blind_pass']}/60 -> {sonnet_dec_cf1b['blind_pass']}/60, reducing gain to {sonnet_dec_cf1b['gain_pp']:+.1f} pp "
                f"(8-row KL [{sonnet_dec_cf1b['kl_8row_95'][0]:+.1f}, {sonnet_dec_cf1b['kl_8row_95'][1]:+.1f}]). "
                "Full tables saved to results/b4_abstention_and_counterfactuals.json, results/b4_abstention_restart_audit.csv, "
                "results/b4_counterfactual_fallback.csv, and results/b4_per_target_counterfactuals.csv."
            ),
        },
    }
    write_json(RESULTS_DIR / "revision.json", revision_json)
    print(f"[revision] ALL DONE in {time.perf_counter() - t_all:.1f}s -> {RESULTS_DIR / 'revision.json'}")


if __name__ == "__main__":
    main()
