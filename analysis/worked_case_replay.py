"""Zero-model-call replays behind the latency-decoupling figure and the two worked-case figures.

PE-11: the live GPT-6.1-Sol traces are rescored with an independent check of the shared start
before any decision. A start that passes is kept in both arms; on the 42 starts that fail, the check
charge (the task's check reserve) is subtracted from the higher cap and each live higher-cap handoff
is kept only if it still fits. The rescoring must reproduce the reported 19 versus 19 (one failing-start
airfoil per arm) and the masked rib-cell pass that the added charge pushes over the cap.

PE-14 / PE-19, rib cell: the second axial-dominant brief. Its shared start is probed with the
registered strip-width step, as the controller does, on the 52 x 52 forward image; the exact reference
design of the same brief is solved on the forward image and by the independent check.

PE-14, linkage: the numerical controller's higher-cap misses and the same-start replays of the
release, with the checker's indexed path error and full-cycle transmission angles.

The engineering solvers are deterministic and are called only for the rib-cell start, its four probes,
the exact reference design and the 60 shared starts; no language model is called. Outputs go to
results/ beside this file.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = REPO / "data" / "replays"
PASS = "verified_pass"
TASKS = ("airfoil", "cell", "linkage")
RIB_TARGET = "target-022"  # second axial-dominant rib-cell brief (Supplementary cell forensics)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The zero-call revision script supplies the loaders and puts the study package on the path.
rev1 = load("rev1_analyses", HERE / "revision_analyses_pass2.py")
from inverse_repair import geometry as geo  # noqa: E402
from inverse_repair.controller import coordinates, design  # noqa: E402
from inverse_repair.packet import maximum, residual  # noqa: E402
from inverse_repair.physics import Physics  # noqa: E402


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rules(task):
    """The registered physical rules of a task, read from the geometry module."""
    for value in vars(geo).values():
        if isinstance(value, dict) and isinstance(value.get(task), dict) and "linkage" in value:
            return value[task]
    raise KeyError(task)


def image(widths, n):
    pts = (np.indices((n, n)).reshape(2, -1).T + 0.5) / n
    return geo.strip_membership(pts, widths).reshape(n, n)


def main():
    OUT.mkdir(exist_ok=True)
    inputs = rev1.load_all_inputs()
    cache = tempfile.TemporaryDirectory(dir=HERE)
    physics = Physics(inputs["config"], Path(cache.name))
    tids, targets = inputs["target_order"], inputs["targets"]
    live = {(h["target_id"], h["arm"], h["checkpoint"]): h for h in inputs["handoffs_orig"] if h["canonical"]}

    # ---------------------------------------------------------------- PE-11 upfront start check
    start_ok = {}
    for t in tids:
        g0 = [float(x) for x in inputs["bundles"][t][0][1]]
        start_ok[t] = physics.verify(targets[t]["task"], g0, targets[t]["target"])["status"] == PASS
    by_task = {task: sum(start_ok[t] for t in tids if targets[t]["task"] == task) for task in TASKS}
    assert sum(start_ok.values()) == 18 and by_task == {"airfoil": 16, "cell": 2, "linkage": 0}
    budget = inputs["budget"]
    check_s = {task: 60 * float(budget[task]["workloads"][0]["component_minutes"]["checker"]) for task in TASKS}
    assert np.allclose([check_s[t] for t in TASKS], [0.0177, 0.4096, 0.00015], atol=6e-5), check_s
    rows, kept = [], {"aware": {}, "blind": {}}
    for t in tids:
        task = targets[t]["task"]
        row = {"target_id": t, "task": task, "start_verified": start_ok[t], "check_charge_s": round(check_s[task], 5)}
        for arm in ("aware", "blind"):
            h = live[t, arm, 2]
            dep, cap = 60 * h["deployment_minutes"], 60 * h["cap"]
            fits = h["status"] == PASS and dep + check_s[task] <= cap
            kept[arm][t] = start_ok[t] or fits
            row |= {f"{arm}_live_status": h["status"], f"{arm}_charged_s": round(dep, 3), "cap_s": round(cap, 4),
                    f"{arm}_retained_pass": kept[arm][t],
                    f"{arm}_failing_start_pass": (not start_ok[t]) and fits}
        rows.append(row)
    write_csv(OUT / "pe11_upfront_retention_per_target.csv", rows)
    total = {arm: sum(kept[arm].values()) for arm in kept}
    failing = {arm: {task: sum(r[f"{arm}_failing_start_pass"] for r in rows if r["task"] == task) for task in TASKS}
               for arm in kept}
    assert total == {"aware": 19, "blind": 19}, total
    assert failing["aware"] == failing["blind"] == {"airfoil": 1, "cell": 0, "linkage": 0}, failing
    # The masked rib-cell pass that the added check charge moves over the cap.
    lost = [r for r in rows if r["task"] == "cell" and r["blind_live_status"] == PASS and not r["start_verified"]]
    assert len(lost) == 1 and abs(lost[0]["blind_charged_s"] - 12.214) < 0.002
    assert lost[0]["blind_charged_s"] + check_s["cell"] > lost[0]["cap_s"]
    disc = {}
    for scheme, vec in (("live", {a: {t: live[t, a, 2]["status"] == PASS for t in tids} for a in kept}),
                        ("upfront", kept)):
        for task in TASKS:
            ids = [t for t in tids if targets[t]["task"] == task]
            disc[f"{scheme}/{task}"] = {
                "aware": sum(vec["aware"][t] for t in ids), "masked": sum(vec["blind"][t] for t in ids),
                "aware_only": sum(vec["aware"][t] and not vec["blind"][t] for t in ids),
                "masked_only": sum(vec["blind"][t] and not vec["aware"][t] for t in ids)}
    upfront = {"totals": total, "failing_start_by_task": failing, "starts_verified_by_task": by_task,
               "check_charge_s": check_s, "discordance": disc,
               "masked_cell_pass_lost": {k: lost[0][k] for k in ("blind_charged_s", "cap_s", "check_charge_s")}}

    # ---------------------------------------------------------------- PE-14 / PE-19 rib cell
    trow = targets[RIB_TARGET]
    assert trow["task"] == "cell" and trow["family"] == "positive"
    target = trow["target"]
    n = int(inputs["config"]["cell"]["raster_resolution"])
    h = float(inputs["config"]["controller"]["probe_fraction"])
    g0 = [float(x) for x in inputs["bundles"][RIB_TARGET][0][1]]
    f0 = physics.forward("cell", g0)
    v0 = physics.verify("cell", g0, target)
    z = coordinates("cell", g0)
    im0 = image(g0, n)
    probes = []
    images = {"start": im0}
    for i in range(4):
        sign = 1.0 if z[i] + h <= 1.0 else -1.0
        q = z.copy()
        q[i] += sign * h
        gp = design("cell", q)
        fp = physics.forward("cell", gp)
        imp = image(gp, n)
        images[f"probe{i + 1}"] = imp
        probes.append({"strip": i + 1, "width_before": g0[i], "width_after": gp[i], "step": gp[i] - g0[i],
                       "pixels_changed": int((imp != im0).sum()), "response": fp["response"],
                       "response_change": float(np.max(np.abs(np.subtract(fp["response"], f0["response"]))))})
    assert all(p["pixels_changed"] == 0 and p["response_change"] == 0 for p in probes)
    wit = inputs["wit_map"][(trow["task"], trow["family"], trow["draw_index"])]
    gw = [float(x) for x in wit["geometry"]]
    fw = physics.forward("cell", gw)
    vw = physics.verify("cell", gw, target)
    images["reference"] = image(gw, n)
    tol = rules("cell")["property_tolerance"]
    scaled_ref = maximum("cell", residual("cell", np.asarray(fw["response"]), target))
    scaled_start = maximum("cell", residual("cell", np.asarray(f0["response"]), target))
    per = {r["target_id"]: r for r in csv.DictReader(open(OUT / "revision_pass2/"
                                                          "b3_rib_cell_per_target.csv", encoding="utf-8"))}
    assert abs(scaled_ref - float(per[RIB_TARGET]["truth_fwd_res"])) < 1e-4 and scaled_ref > 1
    assert int(per[RIB_TARGET]["g0_zero_probes"]) == 4
    assert vw["status"] == PASS
    rib = {"target_id": RIB_TARGET, "label": "Axial-dominant strips 2", "raster_n": n, "pixel_pitch": 1 / n,
           "probe_fraction": h, "target": target, "tolerance": tol,
           "start": {"widths": g0, "forward": f0["response"], "forward_scaled_error": scaled_start,
                     "independent": v0["fine"], "independent_status": v0["status"]},
           "probes": probes,
           "reference": {"widths": gw, "forward": fw["response"], "forward_scaled_error": scaled_ref,
                         "independent": vw["fine"], "independent_error": vw["error"],
                         "guard": vw["discretization_guard"], "independent_status": vw["status"]}}
    np.savez_compressed(OUT / "pe14_rib_cell_images.npz", **{k: v.astype(np.uint8) for k, v in images.items()})

    # ---------------------------------------------------------------- PE-14 linkage
    replay = [json.loads(x) for x in (rev1.BASELINE_ROOT / "runs/full/replay.jsonl").read_text("utf-8").splitlines()]
    link_rules = rules("linkage")
    misses = []
    for t in tids:
        if targets[t]["task"] != "linkage" or live[t, "numerical", 2]["status"] == PASS:
            continue
        hnum = live[t, "numerical", 2]
        tries = [r for r in replay if r["target_id"] == t and r["checkpoint"] == 2 and r["handoff"]]
        best = min(tries, key=lambda r: (r["handoff"]["status"] != PASS,
                                         r["handoff"]["checker"]["maximum_error"]))
        misses.append({"target_id": t, "family": targets[t]["family"],
                       "numerical": {"geometry": hnum["geometry"], "status": hnum["status"],
                                     "error": hnum["checker"]["maximum_error"],
                                     "transmission": hnum["checker"]["transmission_angles"]},
                       "replay": {"route": best["first_action"], "geometry": best["handoff"]["geometry"],
                                  "status": best["handoff"]["status"],
                                  "error": best["handoff"]["checker"]["maximum_error"],
                                  "transmission": best["handoff"]["checker"]["transmission_angles"]},
                       "recovered": best["state"] == "recovered"})
    assert len(misses) == 9 and sum(m["recovered"] for m in misses) == 5
    linkage = {"tolerance": link_rules["path_tolerance"],
               "transmission_limits": link_rules["transmission_angle_degrees"],
               "index_angles_degrees": link_rules["index_angles_degrees"], "misses": misses}

    doc = {"purpose": "Zero-model-call replays for the latency-decoupling (PE-11) and worked-case (PE-14, PE-19) "
                      "figures.", "llm_calls": 0, "upfront_start_check": upfront, "rib_cell": rib,
           "linkage": linkage}
    (OUT / "pe11_pe14_worked_cases.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    cache.cleanup()
    print(json.dumps({"upfront": total, "failing": failing, "rib_scaled_ref": round(scaled_ref, 4),
                      "rib_status": vw["status"], "recovered": sum(m["recovered"] for m in misses)}))


if __name__ == "__main__":
    main()
