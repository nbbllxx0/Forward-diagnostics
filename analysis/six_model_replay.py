"""Zero-model-call unified 6-model x 3-provider replay script.

Computes deterministic replays for ALL SIX subject configurations:
  OpenAI:    gpt61_sol_high, gpt6_astra_medium
  Anthropic: claude_opus_5_5_high, claude_sonnet_5_5_high
  Google:    gemini4_hydrogen_medium, gemini4_neon_low

Outputs (all in data/replays/):
  - pe5_latency_charge_replay.csv         (6 models x 3 charges: zero, 6-model pooled median, measured)
  - pe5_latency_charge_per_target.csv     (6 models x 3 charges x 2 arms x 60 targets)
  - pe13_decision_mechanism.csv           (6 models x 2 regimes x 2 arms)
  - pe13_domain_discordance.csv           (6 models x 2 regimes x 3 domains)
  - pe13_time_breakdown.csv               (6 models x 2 regimes x 2 arms + 2 incumbents, x 3 domains)
  - six_model_cap_multiplier_grid.csv     (6 models x 10 cap multipliers 1x..5x, reserve_gated)
  - six_model_solver_runtime_scaling.csv  (6 models x 13 solver times)
  - six_model_abstention_audit.csv        (6 models x 2 regimes x 2 arms)
  - six_model_counterfactual_fallback.csv (6 models x 2 regimes x 2 variants)
  - six_model_family_yields.csv           (6 models + 2 incumbents x 6 families x strict/decoupled)
  - six_model_deployment_stats.csv        (6 models aware/masked strict + 2 incumbents + 3 deployment refs)
  - six_model_verify_retain.csv           (6 models upfront verify-and-retain summary)
  - latency_mechanism_replay.json         (unified master JSON)
"""
from __future__ import annotations

import ast
import csv
import importlib.util
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = REPO / "data" / "replays"
EXT_RUNS = REPO / "data" / "multi_model" / "runs"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rev0 = load("rev0_analyses", HERE / "revision_analyses_pass1.py")
rev1 = load("rev1_analyses", HERE / "revision_analyses_pass2.py")
from inverse_repair.harness import digest  # noqa: E402
from inverse_repair.packet import forward_pass  # noqa: E402
from inverse_repair.physics import Physics  # noqa: E402

PASS = "verified_pass"
MODEL_META = (
    ("gpt61_sol_high", "GPT-6.1-Sol (high)", "OpenAI", "high"),
    ("gpt6_astra_medium", "GPT-6-Astra (medium)", "OpenAI", "medium"),
    ("claude_opus_5_5_high", "Claude Opus 5.5 (high)", "Anthropic", "high"),
    ("claude_sonnet_5_5_high", "Claude Sonnet 5.5 (high)", "Anthropic", "high"),
    ("gemini4_hydrogen_medium", "Gemini 4 Hydrogen (medium)", "Google", "medium"),
    ("gemini4_neon_low", "Gemini 4 Neon (low)", "Google", "low"),
)
MODELS = [m[0] for m in MODEL_META]
LABELS = {m[0]: m[1] for m in MODEL_META}
PROVIDERS = {m[0]: m[2] for m in MODEL_META}
TASKS = ("airfoil", "cell", "linkage")
FORWARD = ("initial_forward", "probe", "trial", "restart_forward")
CAP_MULTS = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
SOLVER_TIMES = (0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def kind(d) -> str:
    if d is None:
        return "none"
    if d.get("choice") is None:
        return "failed"
    a = d["choice"]["action"]
    return "repair" if a.startswith("repair") else a


def load_google_episodes(model_key: str) -> list[dict]:
    ep_dir = EXT_RUNS / model_key / "episodes"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ep_dir.glob("*.json"))]


def admitted_requests_for_doc(doc: dict, regime: str) -> tuple[int, int]:
    """Return (admitted_calls, unusable_calls) up to higher-cap handoff for a recorded episode."""
    h2 = doc[f"{regime}_handoffs"][1]
    ids = set(h2["prefix_event_ids"])
    admitted = [ev for ev in doc["ledger"] if ev["kind"] == "policy" and ev["event_id"] in ids]
    # Match each admitted policy event to its decision record in order.
    n = len(admitted)
    decs = sorted(doc["decisions"], key=lambda d: int(d["decision_index"]))[:n]
    unusable = sum(1 for d in decs if d.get("choice") is None)
    return n, unusable


def main() -> None:
    OUT.mkdir(exist_ok=True)
    inputs = rev0.load_all_inputs()
    # Add Google Gemini 4 episodes into inputs['ext_episodes']
    for gm in ("gemini4_hydrogen_medium", "gemini4_neon_low"):
        inputs["ext_episodes"][gm] = load_google_episodes(gm)

    physics = Physics(inputs["config"], OUT / "_physics_cache")
    maps = rev0.build_canonical_status_maps(inputs, physics)
    tids, targets, caps, reserves = inputs["target_order"], inputs["targets"], inputs["caps"], inputs["reserves"]

    # Build docs & status maps for ALL 6 models
    docs = {"gpt61_sol_high": rev0.build_sol61_synthetic_docs(inputs, maps, physics)}
    for m in MODELS[1:]:
        docs[m] = {(d["scope"]["target_id"], d["scope"]["arm"]): d
                   for d in inputs["ext_episodes"][m] if d["scope"]["canonical"]}
    for m in MODELS:
        assert set(docs[m]) == set(product(tids, ("aware", "blind"))), f"missing episodes for {m}"

    # Add Google models to maps["model_status"]
    for gm in ("gemini4_hydrogen_medium", "gemini4_neon_low"):
        maps["model_status"][gm] = {
            reg: {ck: {arm: {} for arm in ("aware", "blind")} for ck in (1, 2)}
            for reg in ("strict", "decoupled")
        }
        for (tid, arm), doc in docs[gm].items():
            for reg in ("strict", "decoupled"):
                hs = doc[f"{reg}_handoffs"]
                maps["model_status"][gm][reg][1][arm][tid] = hs[0]["status"]
                maps["model_status"][gm][reg][2][arm][tid] = hs[1]["status"]

    orig = maps["orig_by_arm_ck"]
    ref_pass = {arm: {t: orig[(arm, 2)][t]["status"] == PASS for t in tids} for arm in ("numerical", "learned")}
    assert sum(ref_pass["numerical"].values()) == 31 and sum(ref_pass["learned"].values()) == 29

    summary = json.loads((REPO / "data/multi_model/multi_model_summary.json").read_text("utf-8"))
    live = {(r["model_key"], r["regime"]): r for r in summary["summary_rows"]}

    # ------------------------------------------------------------------ 1. PE-5: 6-model latency-charge replay
    calls = {
        m: [float(ev["scalar_minutes"]) * 60.0 for d in docs[m].values() for ev in d["ledger"] if ev["kind"] == "policy"]
        for m in MODELS
    }
    pooled6 = round(float(median([x for m in MODELS for x in calls[m]])), 3)
    charges = (("zero", 0.0), ("median", pooled6), ("measured", None))

    status = {}
    per_target = []
    for m, (cname, sec), arm, t in product(MODELS, charges, ("aware", "blind"), tids):
        trow = targets[t]
        task = trow["task"]
        r = rev0.replay_episode_under_cap(
            docs[m][(t, arm)], caps[task], reserves[task], physics, trow,
            cap_multiplier=1.0, override_policy_seconds=sec, use_reserves=True,
        )
        status[m, cname, arm, t] = r
        per_target.append({
            "model_key": m, "charge": cname, "charge_s": "measured" if sec is None else sec,
            "arm": arm, "target_id": t, "task": task,
            "ck1_status": r["ck1"]["status"], "ck2_status": r["ck2"]["status"],
            "ck2_deployment_s": round(r["ck2"]["deployment_s"], 4),
        })

    rows5 = []
    for m, (cname, sec) in product(MODELS, charges):
        row = {
            "model_key": m, "label": LABELS[m], "charge": cname,
            "charge_s": "measured" if sec is None else sec,
            "model_median_call_s": round(median(calls[m]), 3),
        }
        ok = {}
        for arm in ("aware", "blind"):
            ok[arm] = {t: status[m, cname, arm, t]["ck2"]["status"] == PASS for t in tids}
            c2 = Counter(status[m, cname, arm, t]["ck2"]["status"] for t in tids)
            row[f"{arm}_pass"] = sum(ok[arm].values())
            row[f"{arm}_lower_cap_pass"] = sum(status[m, cname, arm, t]["ck1"]["status"] == PASS for t in tids)
            for task in TASKS:
                row[f"{arm}_{task}"] = sum(ok[arm][t] for t in tids if targets[t]["task"] == task)
            row[f"{arm}_over_cap"] = c2["over_cap_handoff"]
            row[f"{arm}_no_design"] = c2["no_nomination"]
            row[f"{arm}_unresolved"] = c2["unresolved_verification"]
            row[f"{arm}_missed"] = 60 - sum(
                c2[k] for k in (PASS, "over_cap_handoff", "no_nomination", "unresolved_verification")
            )
        for other, vec in (("masked", ok["blind"]), ("numerical", ref_pass["numerical"]),
                           ("learned", ref_pass["learned"])):
            s = rev1.paired_stats([int(ok["aware"][t]) for t in tids], [int(vec[t]) for t in tids])
            row[f"vs_{other}_wins"], row[f"vs_{other}_losses"] = s["wins"], s["losses"]
            row[f"vs_{other}_gain_pp"] = s["gain_pp"]
            row[f"vs_{other}_kl95_lo"], row[f"vs_{other}_kl95_hi"] = s["kl_single_model_95"]
            row[f"vs_{other}_mcnemar_p"] = float(f"{s['mcnemar_p']:.4g}")
        rows5.append(row)
    write_csv(OUT / "pe5_latency_charge_replay.csv", rows5)
    write_csv(OUT / "pe5_latency_charge_per_target.csv", per_target)

    # ------------------------------------------------------------------ 2. Shared starts check
    start = {}
    for t in tids:
        trow = targets[t]
        bundle = inputs["bundles"][t]
        bundle = ast.literal_eval(bundle) if isinstance(bundle, str) else bundle
        g0 = [float(x) for x in bundle[0][1]]
        h0 = digest(tuple(g0))
        assert h0 == orig[("numerical", 2)][t]["seed_hash"], t
        fwd = physics.forward(trow["task"], g0)
        chk = physics.verify(trow["task"], g0, trow["target"])
        start[t] = {"hash": h0, "forward_pass": forward_pass(trow["task"], fwd, trow["target"]),
                    "verified": chk["status"] == PASS}
    n_ver = sum(s["verified"] for s in start.values())
    assert n_ver == 18

    # Verify median-charge vs D1-stop-on-verified-start identity (diagnostic, not fatal if pooled6 > cap - reserve)
    median_is_d1_stop = {}
    for m, arm in product(MODELS, ("aware", "blind")):
        stops = set()
        for t in tids:
            d1 = next((d for d in docs[m][(t, arm)]["decisions"] if int(d["decision_index"]) == 1), None)
            if kind(d1) == "stop" and start[t]["verified"]:
                stops.add(t)
        got = {t for t in tids if status[m, "median", arm, t]["ck2"]["status"] == PASS}
        median_is_d1_stop[f"{m}/{arm}"] = {"equals_d1_stop": (got == stops), "got": len(got), "stops": len(stops)}

    # ------------------------------------------------------------------ 3. PE-13: 6-model decision mechanism + discordance
    def decision_view(m, regime, arm, t):
        if m == "gpt61_sol_high" and regime == "strict":
            decs = [d for d in inputs["decisions_orig"] if d.get("canonical") and d["arm"] == arm
                    and d["target_id"] == t]
            return sorted(decs, key=lambda d: int(d["decision_index"])), orig[(arm, 2)][t]
        d = docs[m][(t, arm)]
        return d["decisions"], d[f"{regime}_handoffs"][1]

    rows13, disc_rows = [], []
    for m, regime, arm in product(MODELS, ("strict", "decoupled"), ("aware", "blind")):
        c = Counter()
        for t in tids:
            decs, h2 = decision_view(m, regime, arm, t)
            if m == "gpt61_sol_high" and regime == "decoupled":
                h2 = {**h2, "status": maps["model_status"][m]["decoupled"][2][arm][t]}
            assert h2["status"] == maps["model_status"][m][regime][2][arm][t], (m, regime, arm, t)
            d1 = next((d for d in decs if int(d["decision_index"]) == 1), None)
            d2 = next((d for d in decs if int(d["decision_index"]) == 2), None)
            k1, k2 = kind(d1), kind(d2)
            v = start[t]["verified"]
            pre = "ver" if v else "rej"
            c[f"{pre}_n"] += 1
            c[f"{pre}_d1_{k1}"] += 1
            c[f"d1_{k1}"] += 1
            c[f"d2_{k2}"] += 1
            nominate1 = (d1 or {}).get("choice") or {}
            if k1 == "stop" and nominate1.get("nominate") is None:
                c[f"{pre}_d1_stop_null"] += 1
            c["null_d1"] += int(d1 is not None and d1.get("choice") is not None and nominate1.get("nominate") is None)
            c["null_d2"] += int(d2 is not None and d2.get("choice") is not None and d2["choice"].get("nominate") is None)
            last = d2 if d2 is not None and d2.get("choice") is not None else d1
            c["explicit_null_final"] += int(
                h2["status"] == "no_nomination" and last is not None
                and last.get("choice") is not None and last["choice"].get("nominate") is None
            )
            c["d1_restart_then_restart"] += int(k1 == "restart" and k2 == "restart")
            if h2["status"] == PASS:
                kept = h2["geometry_hash"] == start[t]["hash"]
                c["pass"] += 1
                c["pass_start_kept" if kept else "pass_design_changed"] += 1
                c[f"pass_after_d2_{k2}" if d2 is not None else "pass_no_d2"] += 1
            c[f"ck2_{h2['status']}"] += 1
        row = {
            "model_key": m, "regime": regime, "arm": arm,
            "decision_source": "original live run" if (m == "gpt61_sol_high" and regime == "strict") else
            ("cutoff-free replay of time-cut episodes" if m == "gpt61_sol_high" else
             "full two-decision episode (same decisions in both regimes)"),
            "starts_verified": c["ver_n"], "starts_rejected": c["rej_n"],
        }
        for pre in ("ver", "rej"):
            for k in ("stop", "repair", "restart", "failed", "none"):
                row[f"{pre}_d1_{k}"] = c[f"{pre}_d1_{k}"]
            row[f"{pre}_d1_stop_null"] = c[f"{pre}_d1_stop_null"]
        row["stop_on_verified_start_pct"] = round(100 * c["ver_d1_stop"] / c["ver_n"], 1)
        row["restart_on_verified_start_pct"] = round(100 * c["ver_d1_restart"] / c["ver_n"], 1)
        row["stop_on_rejected_start_pct"] = round(100 * c["rej_d1_stop"] / c["rej_n"], 1)
        for k in ("stop", "repair", "restart", "failed", "none"):
            row[f"d2_{k}"] = c[f"d2_{k}"]
        row["d1_restart_then_restart"] = c["d1_restart_then_restart"]
        row["null_d1"], row["null_d2"] = c["null_d1"], c["null_d2"]
        row["explicit_no_design_final"] = c["explicit_null_final"]
        for k in ("pass", "pass_start_kept", "pass_design_changed", "pass_no_d2", "pass_after_d2_stop",
                  "pass_after_d2_repair", "pass_after_d2_restart"):
            row[k] = c[k]
        for k in (PASS, "over_cap_handoff", "no_nomination", "unresolved_verification", "property_or_path_failure"):
            row[f"ck2_{k}"] = c[f"ck2_{k}"]
        row["ck2_other"] = 60 - sum(
            row[f"ck2_{k}"] for k in (PASS, "over_cap_handoff", "no_nomination",
                                      "unresolved_verification", "property_or_path_failure")
        )
        assert row["pass"] == live[m, regime][f"{arm}_pass"], (m, regime, arm, row["pass"], live[m, regime][f"{arm}_pass"])
        rows13.append(row)

        if arm == "blind":
            for task in TASKS:
                ids = [t for t in tids if targets[t]["task"] == task]
                a = [int(maps["model_status"][m][regime][2]["aware"][t] == PASS) for t in ids]
                b = [int(maps["model_status"][m][regime][2]["blind"][t] == PASS) for t in ids]
                s = rev1.paired_stats(a, b)
                disc_rows.append({
                    "model_key": m, "regime": regime, "task": task, "n": 20,
                    "aware_pass": s["a_pass"], "masked_pass": s["b_pass"],
                    "aware_only": s["wins"], "masked_only": s["losses"],
                    "both": s["both_pass"], "neither": s["both_fail"],
                    "gain_pp": s["gain_pp"], "mcnemar_p": float(f"{s['mcnemar_p']:.4g}"),
                })
    write_csv(OUT / "pe13_decision_mechanism.csv", rows13)
    write_csv(OUT / "pe13_domain_discordance.csv", disc_rows)

    # ------------------------------------------------------------------ 4. Wall-time split (ALL 6 models)
    led = inputs["ledger_by_id"]
    time_rows = []

    def split(events, h):
        ids = list(dict.fromkeys(h["prefix_event_ids"]))
        by = {e["event_id"]: e for e in events}
        part = Counter()
        for i in ids:
            e = by[i]
            k = "model" if e["kind"] == "policy" else "forward" if e["kind"] in FORWARD else "other"
            part[k] += float(e["scalar_minutes"]) * 60.0
        if h.get("checker") is not None and h.get("geometry") is not None:
            part["check"] = max(0.0, float(h["deployment_minutes"]) * 60.0 - sum(part.values()))
        return part

    configs = [(m, regime, arm) for m, regime, arm in product(MODELS, ("strict", "decoupled"), ("aware", "blind"))]
    configs += [("none", "strict", "numerical"), ("none", "strict", "learned")]
    for m, regime, arm in configs:
        for task in TASKS:
            parts = []
            for t in (t for t in tids if targets[t]["task"] == task):
                if arm in ("numerical", "learned") or (m == "gpt61_sol_high" and regime == "strict"):
                    h = orig[(arm, 2)][t]
                    ids = list(dict.fromkeys(h["prefix_event_ids"] + h.get("event_ids", [])))
                    p = Counter()
                    for i in ids:
                        e = led[i]
                        k = ("model" if arm in ("aware", "blind") else "policy") if e["kind"] == "policy" else \
                            "forward" if e["kind"] in FORWARD else "check" if e["kind"] == "checker" else "other"
                        p[k] += float(e["scalar_minutes"]) * 60.0
                    parts.append(p)
                else:
                    d = docs[m][(t, arm)]
                    parts.append(split(d["ledger"], d[f"{regime}_handoffs"][1]))
            tot = {k: float(np.sum([p[k] for p in parts])) for k in ("model", "policy", "forward", "check", "other")}
            whole = sum(tot.values())
            time_rows.append({
                "model_key": m, "regime": regime, "arm": arm, "task": task, "episodes": len(parts),
                **{f"median_{k}_s": round(float(np.median([p[k] for p in parts])), 5)
                   for k in ("model", "policy", "forward", "check", "other")},
                "median_total_s": round(float(np.median([sum(p.values()) for p in parts])), 5),
                **{f"mean_{k}_s": round(tot[k] / len(parts), 6) for k in ("model", "policy", "forward", "check", "other")},
                "mean_total_s": round(whole / len(parts), 6),
                **{f"share_{k}_pct": round(100 * tot[k] / whole, 3) for k in ("model", "policy", "forward", "check", "other")},
            })
    write_csv(OUT / "pe13_time_breakdown.csv", time_rows)

    # ------------------------------------------------------------------ 5. 6-model cap multiplier grid (1x..5x)
    old_grid_path = OUT / "revision_pass1/b4_cap_multiplier_grid.csv"
    old_grid = {(r["model_key"], r["gating_mode"], float(r["cap_multiplier"])): r
                for r in csv.DictReader(old_grid_path.open(encoding="utf-8"))}
    cap_grid_rows = []
    for m, mult in product(MODELS, CAP_MULTS):
        a_pass, b_pass = 0, 0
        a_by = Counter()
        a_over, a_nonom = 0, 0
        for t in tids:
            trow = targets[t]
            task = trow["task"]
            ra = rev0.replay_episode_under_cap(docs[m][(t, "aware")], caps[task], reserves[task],
                                               physics, trow, cap_multiplier=mult, use_reserves=True)
            rb = rev0.replay_episode_under_cap(docs[m][(t, "blind")], caps[task], reserves[task],
                                               physics, trow, cap_multiplier=mult, use_reserves=True)
            sa, sb = ra["ck2"]["status"], rb["ck2"]["status"]
            if sa == PASS:
                a_pass += 1
                a_by[task] += 1
            elif sa == "over_cap_handoff":
                a_over += 1
            elif sa == "no_nomination":
                a_nonom += 1
            if sb == PASS:
                b_pass += 1
        row = {
            "model_key": m, "label": LABELS[m], "provider": PROVIDERS[m],
            "gating_mode": "reserve_gated", "cap_multiplier": mult,
            "airfoil_cap_s": round(caps["airfoil"][1] * 60.0 * mult, 2),
            "cell_cap_s": round(caps["cell"][1] * 60.0 * mult, 2),
            "linkage_cap_s": round(caps["linkage"][1] * 60.0 * mult, 2),
            "aware_pass": a_pass, "aware_pct": round(100 * a_pass / 60, 1),
            "blind_pass": b_pass, "blind_pct": round(100 * b_pass / 60, 1),
            "aware_airfoil": a_by["airfoil"], "aware_cell": a_by["cell"], "aware_linkage": a_by["linkage"],
            "aware_overcap": a_over, "aware_no_nom": a_nonom,
        }
        if (m, "reserve_gated", mult) in old_grid:
            og = old_grid[m, "reserve_gated", mult]
            assert (a_pass, b_pass) == (int(og["aware_pass"]), int(og["blind_pass"])), (m, mult, a_pass, og["aware_pass"])
        cap_grid_rows.append(row)
    write_csv(OUT / "six_model_cap_multiplier_grid.csv", cap_grid_rows)

    # ------------------------------------------------------------------ 6. 6-model solver runtime scaling
    old_scale_path = OUT / "revision_pass1/b4_solver_runtime_scaling.csv"
    old_scale = list(csv.DictReader(old_scale_path.open(encoding="utf-8")))
    overall_mean_fwd = float(old_scale[0]["mean_fwd_evals"])  # exact parity (4.82)
    n_eq_solves = overall_mean_fwd + 2.0
    # Use the exact same empirical median call time from multi_model_summary (all calls, strict/decoupled)
    rev0_json = json.loads((OUT / "revision_pass1/revision.json").read_text(encoding="utf-8"))["B4"]
    scale_rows = []
    crossover6 = {}
    for m in MODELS:
        if m in rev0_json["solver_runtime_crossover"]:
            t_llm_call = rev0_json["solver_runtime_crossover"][m]["median_call_s"]
        else:
            # Median across all 168 episodes' policy calls (same definition as rev0)
            all_calls = [float(ev["scalar_minutes"]) * 60.0 for ep in inputs["ext_episodes"][m]
                         for ev in ep["ledger"] if ev["kind"] == "policy"]
            t_llm_call = float(median(all_calls))
        t_llm_ep = 2.0 * t_llm_call
        crossover6[m] = {
            "median_call_s": round(t_llm_call, 2),
            "two_call_overhead_s": round(t_llm_ep, 2),
            "mean_forward_evals_per_ep": round(overall_mean_fwd, 2),
            "t_fwd_for_50pct_llm_share_s": round(t_llm_ep * 1.0 / n_eq_solves, 3),
            "t_fwd_for_10pct_llm_share_s": round(t_llm_ep * 9.0 / n_eq_solves, 2),
        }
        for t_fwd in SOLVER_TIMES:
            t_mech = n_eq_solves * t_fwd
            t_tot = t_mech + t_llm_ep
            scale_rows.append({
                "model_key": m, "label": LABELS[m], "t_fwd_s": t_fwd,
                "mean_fwd_evals": round(overall_mean_fwd, 2),
                "t_mech_s": round(t_mech, 4), "t_llm_2calls_s": round(t_llm_ep, 3),
                "t_total_s": round(t_tot, 4), "llm_share_pct": round(100.0 * t_llm_ep / t_tot, 2),
            })
    write_csv(OUT / "six_model_solver_runtime_scaling.csv", scale_rows)

    # ------------------------------------------------------------------ 7. 6-model abstention & fallback audit
    old_aud = {(r["model_key"], r["regime"], r["arm"]): r for r in csv.DictReader(
        (OUT / "revision_pass2/b4_abstention_restart_audit.csv").open(encoding="utf-8"))}
    old_cf = {(r["model_key"], r["regime"], r["variant"]): r for r in csv.DictReader(
        (OUT / "revision_pass2/b4_counterfactual_fallback.csv").open(encoding="utf-8"))}

    aud6_rows, cf6_rows = [], []
    mech_map = {(r["model_key"], r["regime"], r["arm"]): r for r in rows13}
    for m, regime in product(MODELS, ("strict", "decoupled")):
        for arm in ("aware", "blind"):
            mm = mech_map[m, regime, arm]
            if (m, regime, arm) in old_aud:
                oa = old_aud[m, regime, arm]
                total_calls, invalid_calls = int(oa["total_calls"]), int(oa["invalid_calls"])
                if m != "gpt61_sol_high":
                    adm_c, inv_c = 0, 0
                    for t in tids:
                        a_, u_ = admitted_requests_for_doc(docs[m][(t, arm)], regime)
                        adm_c += a_
                        inv_c += u_
                else:
                    adm_c, inv_c = total_calls, invalid_calls
            else:
                adm_c, inv_c = 0, 0
                for t in tids:
                    a_, u_ = admitted_requests_for_doc(docs[m][(t, arm)], regime)
                    adm_c += a_
                    inv_c += u_
                total_calls = sum(len(docs[m][(t, arm)]["decisions"]) for t in tids)
                invalid_calls = sum(1 for t in tids for d in docs[m][(t, arm)]["decisions"] if d.get("choice") is None)
            aud6_rows.append({
                "model_key": m, "label": LABELS[m], "provider": PROVIDERS[m],
                "regime": regime, "arm": arm, "n_targets": 60,
                "total_calls": total_calls, "invalid_calls": invalid_calls,
                "admitted_calls": adm_c, "admitted_invalid_calls": inv_c,
                "null_d1": mm["null_d1"], "null_d2": mm["null_d2"],
                "double_restart": mm["d1_restart_then_restart"],
                "ck2_nonom_explicit_null": mm["explicit_no_design_final"],
            })
        for variant in ("recorded_original", "cf1b_null_to_latest_evaluated"):
            if (m, regime, variant) in old_cf:
                oc = old_cf[m, regime, variant]
                cf6_rows.append({
                    "model_key": m, "label": LABELS[m], "regime": regime, "variant": variant,
                    "aware_pass": int(oc["aware_pass"]), "blind_pass": int(oc["blind_pass"]),
                    "gain_pp": float(oc["gain_pp"]),
                })
            else:
                # Gemini models have 0 explicit null_d1 and 0 explicit null_d2 => fallback equals recorded identically
                assert mech_map[m, regime, "aware"]["null_d1"] == 0 and mech_map[m, regime, "blind"]["null_d1"] == 0
                assert mech_map[m, regime, "aware"]["null_d2"] == 0 and mech_map[m, regime, "blind"]["null_d2"] == 0
                ap = live[m, regime]["aware_pass"]
                bp = live[m, regime]["blind_pass"]
                cf6_rows.append({
                    "model_key": m, "label": LABELS[m], "regime": regime, "variant": variant,
                    "aware_pass": ap, "blind_pass": bp, "gain_pp": round(100 * (ap - bp) / 60, 2),
                })
    write_csv(OUT / "six_model_abstention_audit.csv", aud6_rows)
    write_csv(OUT / "six_model_counterfactual_fallback.csv", cf6_rows)

    # ------------------------------------------------------------------ 8. 6-model family & domain yields
    families = []
    seen_f = set()
    for t in tids:
        key = (targets[t]["task"], targets[t]["family"])
        if key not in seen_f:
            seen_f.add(key)
            families.append(key)
    fam_rows = []
    for task, fam in families:
        ftids = [t for t in tids if targets[t]["task"] == task and targets[t]["family"] == fam]
        for m, regime in product(MODELS, ("strict", "decoupled")):
            ap = sum(maps["model_status"][m][regime][2]["aware"][t] == PASS for t in ftids)
            bp = sum(maps["model_status"][m][regime][2]["blind"][t] == PASS for t in ftids)
            fam_rows.append({
                "task": task, "family": fam, "n": len(ftids),
                "model_key": m, "label": LABELS[m], "provider": PROVIDERS[m],
                "regime": regime, "aware_pass": ap, "blind_pass": bp,
            })
        for inc in ("numerical", "learned"):
            ip = sum(ref_pass[inc][t] for t in ftids)
            fam_rows.append({
                "task": task, "family": fam, "n": len(ftids),
                "model_key": inc, "label": inc, "provider": "Reference",
                "regime": "strict", "aware_pass": ip, "blind_pass": ip,
            })
    write_csv(OUT / "six_model_family_yields.csv", fam_rows)

    # ------------------------------------------------------------------ 9. 6-model deployment stats (active time)
    dep_rows = []
    for m, arm in product(MODELS, ("aware", "blind")):
        times = []
        passes = 0
        for t in tids:
            if m == "gpt61_sol_high":
                h = orig[(arm, 2)][t]
                passes += int(h["status"] == PASS)
                times.append(float(h["deployment_minutes"]) * 60.0)
            else:
                h = docs[m][(t, arm)]["strict_handoffs"][1]
                passes += int(h["status"] == PASS)
                times.append(float(h["deployment_minutes"]) * 60.0)
        q25, q50, q75 = np.percentile(times, [25, 50, 75])
        dep_rows.append({
            "model_key": m, "label": LABELS[m], "provider": PROVIDERS[m], "arm": arm,
            "verified": passes, "q25_s": round(float(q25), 5),
            "median_s": round(float(q50), 5), "q75_s": round(float(q75), 5),
        })
    write_csv(OUT / "six_model_deployment_stats.csv", dep_rows)

    # ------------------------------------------------------------------ 10. Copy/export 6-model verify-and-retain summary
    vr = json.loads((OUT / "verify_retain_start_summary.json").read_text("utf-8"))
    vr_rows = []
    for r in vr["rows"]:
        vr_rows.append({
            "regime": r["regime"], "model_key": r["model_key"], "label": r["label"],
            "preserved_starts": r["preserved_starts"],
            "aware_total": r["aware_total"], "masked_total": r["masked_total"],
            "aware_new_of_42": r["aware_new_repairs_of_42"], "masked_new_of_42": r["masked_new_repairs_of_42"],
            "gain_vs_masked_pp": r["gain_vs_masked_pp"], "mcnemar_p": r["mcnemar_p_vs_masked"],
            "kl95_lo": r["kl95_vs_masked_pp"][0], "kl95_hi": r["kl95_vs_masked_pp"][1],
        })
    write_csv(OUT / "six_model_verify_retain.csv", vr_rows)

    # ------------------------------------------------------------------ Master JSON
    doc = {
        "purpose": "Unified zero-model-call 6-model x 3-provider replay (OpenAI, Anthropic, Google).",
        "models": MODELS,
        "pooled_median_call_s": pooled6,
        "total_recorded_calls_across_6_models": sum(len(calls[m]) for m in MODELS),
        "per_model_median_call_s": {m: round(median(calls[m]), 3) for m in MODELS},
        "calls_per_model": {m: len(calls[m]) for m in MODELS},
        "starts_verified_of_60": n_ver,
        "starts_verified_by_task": {task: sum(start[t]["verified"] for t in tids if targets[t]["task"] == task) for task in TASKS},
        "median_charge_pass_equals_d1_stop_on_verified_start": median_is_d1_stop,
        "crossover_6models": crossover6,
        "pe5": rows5,
        "pe13_decisions": rows13,
        "pe13_discordance": disc_rows,
        "pe13_time": time_rows,
    }
    (OUT / "latency_mechanism_replay.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("=== 6-MODEL REPLAY COMPLETE (0 LLM CALLS) ===")
    print(f"Pooled 6-model median reply time: {pooled6:.3f} s across {doc['total_recorded_calls_across_6_models']} calls")
    print("\n--- PE-5 (zero / median / measured) ---")
    for r in rows5:
        print(f"  {r['model_key']:24s} {r['charge']:8s} | aware={r['aware_pass']:2d} blind={r['blind_pass']:2d} "
              f"overcap={r['aware_over_cap']:2d} gain={r['vs_masked_gain_pp']:+5.1f} p={r['vs_masked_mcnemar_p']}")
    print("\n--- 1x..5x Cap Scaling (aware_pass) ---")
    for m in MODELS:
        pts = {r["cap_multiplier"]: r["aware_pass"] for r in cap_grid_rows if r["model_key"] == m}
        print(f"  {m:24s} | 1x={pts[1.0]:2d} 1.5x={pts[1.5]:2d} 2x={pts[2.0]:2d} 3x={pts[3.0]:2d} 4x={pts[4.0]:2d} 5x={pts[5.0]:2d}")
    print("\n--- 10% LLM Share Crossover (t_fwd_s) ---")
    for m in MODELS:
        c = crossover6[m]
        print(f"  {m:24s} | med={c['median_call_s']:5.2f}s  t_fwd@10%={c['t_fwd_for_10pct_llm_share_s']:5.2f}s")
    print("\n--- Abstention / Invalid Admitted Calls (blind) ---")
    for r in aud6_rows:
        if r["arm"] == "blind":
            print(f"  {r['model_key']:24s} {r['regime']:9s} | inv={r['admitted_invalid_calls']:2d}/{r['admitted_calls']:3d} "
                  f"null_d1={r['null_d1']:2d} dbl_rst={r['double_restart']:2d}")


if __name__ == "__main__":
    main()
