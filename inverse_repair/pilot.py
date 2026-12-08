"""Run the preregistered development gate before preparing larger banks."""
import json
import time
from hashlib import file_digest
from pathlib import Path
from statistics import mean

import numpy as np

from . import host_runner, lift_validation
from .controller import local, numerical_policy
from .fixtures import run_fixtures
from .geometry import BOUNDS, NAMES, RULES, TASKS
from .harness import Ledger, append, digest, trajectory
from .packet import ACTION_RESULT, make_packet, PRECONDITIONS
from .physics import Physics
from .precision import precision_forecast
from .targets import draws, Label, starts


LOGS = ("seed_labels", "targets", "starts", "decisions", "handoffs", "replay", "witnesses", "ledger")
REFERENCE_GEOMETRIES = {
    "airfoil": [0.02] * 4 + [0.155] * 4,
    "cell": [0.055, 0.070, 0.080, 0.090],
    "linkage": [0.17, 0.87, 0.72, 0.50, 0.12],
}
DISPOSITIONS = {
    "verified_pass": "The independent checker accepts the nomination within the checkpoint cap.",
    "no_nomination": "There is no committed geometry for this checkpoint.",
    "invalid_geometry": "The committed geometry fails a registered hard geometry rule.",
    "property_or_path_failure": "A converged independent result demonstrates a physical constraint violation.",
    "unresolved_verification": "The check cannot decide within the allowance, including numerical uncertainty.",
    "over_cap_handoff": "The actual deployment-prefix cost plus this checkpoint's check exceeds the cap.",
}
METRICS = (
    "Verified handoff rate by cost cap",
    "Paired verified-handoff gain",
    "Witness attainability and demonstrated recoverability",
    "Independent-check and handoff failure rates",
    "Decision evidence on discordant cases",
    "Repeatability at fixed anchors",
    "End-to-end deployment cost and study effort",
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def hash_file(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def label_bank(out, task, rng, physics, ledger):
    result = []
    for geometry, eligible in draws(task, rng, "development"):
        if not eligible:
            continue
        value, event = ledger.measure("pilot_seed_labels", "label", lambda: physics.forward(task, geometry), {"task": task})
        append(out / "seed_labels.jsonl", {"task": task, "geometry": geometry, "forward": value,
                                         "event_id": event["event_id"]})
        if value.get("converged") and value.get("operable", True) and value.get("response") is not None:
            result.append(Label(tuple(geometry), tuple(value["response"])))
        if len(result) == 8:
            return result


def forced_policy(first_action, settings):
    def choose(packet):
        view = packet["observations"]
        available = {key: {"response": response, "converged": view["convergence"][key],
                           "operable": view["admissibility"][key]}
                     for key, response in view["forward"].items()}
        prior = {**view["agreement"], "probes": view.get("probes")} if "agreement" in view else None
        result = numerical_policy(packet["task"], packet["target"], available, "g1" in available,
                                  prior, settings, packet["decision_index"])
        if packet["decision_index"] == 1:
            return {"action": first_action, "nominate": ACTION_RESULT, "evidence": "rules"}
        return {"action": result.action, "nominate": result.nominate, "evidence": result.evidence}
    return choose


def run_paths(out, task, target, target_id, bundle, seed_event, physics, ledger, settings, caps):
    counts = []
    forward = lambda geometry: physics.forward(task, geometry)
    verify = lambda geometry: physics.verify(task, geometry, target)
    reserves = settings.get("reserves")
    base_scope = {"target_id": target_id, "task": task, "seed_source": bundle[0][0]}
    decisions, baseline = trajectory(task, target, bundle, caps, settings["controller"], None,
                                     forward, verify, ledger, {**base_scope, "arm": "numerical"},
                                     reserves=reserves, seed_events=(seed_event,))
    for choice in decisions:
        append(out / "decisions.jsonl", choice)
    for score in baseline:
        append(out / "handoffs.jsonl", score)
    first_action = decisions[0]["choice"]["action"] if decisions and decisions[0]["choice"] else None
    if any(row["status"] != "verified_pass" for row in baseline):
        for action in ("restart", "repair_small"):
            if action == first_action:
                continue
            policy = forced_policy(action, settings["controller"])
            replay, replay_handoffs = trajectory(task, target, bundle, caps, settings["controller"], policy,
                forward, verify, ledger, {**base_scope, "arm": "forced_" + action},
                reserves=reserves, seed_events=(seed_event,))
            for decision in replay:
                append(out / "decisions.jsonl", decision)
            for base, branch in zip(baseline, replay_handoffs):
                recovered = base["status"] != "verified_pass" and branch["status"] == "verified_pass"
                count = {**branch, "baseline_status": base["status"], "first_action": action,
                         "mechanics_recovered": recovered,
                         "same_cap_recovered": recovered if base["cap"] is not None else None}
                counts.append(count)
                append(out / "replay.jsonl", count)
    return baseline, counts


def calibrate_repair(task, target_id, target, bundle, seed_event, physics, ledger, settings):
    controller = settings["controller"]
    scope = {"task": task, "target_id": target_id}
    geometry = bundle[0][1]
    work = {"seed_bundle": [seed_event], "initial_forward": [], "checker": [], "steps": []}
    base, event = ledger.measure("cap_calibration", "initial_forward", lambda: physics.forward(task, geometry), scope)
    work["initial_forward"].append(event["event_id"])
    for index in (1, 2):
        step = {"transaction": [], "probes": [], "trials": []}
        before, cpu = time.perf_counter(), time.process_time()
        def evaluate(g, kind):
            value, event = ledger.measure("cap_calibration", kind, lambda: physics.forward(task, g), scope)
            step["probes" if kind == "probe" else "trials"].append(event["event_id"])
            return value
        def transaction():
            return make_packet(task, target, None, index,
                               [{"id": "g0", "coordinates": geometry, "provenance": bundle[0][0]}],
                               {"forward": base.get("response")}, False)
        _, event = ledger.measure("cap_calibration", "transaction", transaction, scope)
        step["transaction"].append(event["event_id"])
        state, trial = local(task, target, geometry, base, evaluate, controller, controller["radii"][1], calibration=True)
        measured = [key for ids in step.values() for key in ids]
        extra = max(0, time.perf_counter() - before - 60 * ledger.cost(measured))
        cpu_extra = max(0, time.process_time() - cpu - sum(ledger.by_id[key]["host_cpu_seconds"] for key in measured))
        event = ledger.record("cap_calibration", "repair_overhead", extra, cpu_extra, scope)
        step["transaction"].append(event["event_id"])
        work["steps"].append(step)
    _, event = ledger.measure("cap_calibration", "checker", lambda: physics.verify(task, tuple(geometry), target), scope)
    work["checker"].append(event["event_id"])
    return work


def caps_from_work(work, settings, model_event, ledger):
    if work is None:
        return {"status": "unmeasured", "caps": None}
    data = []
    common = work["seed_bundle"] + work["initial_forward"] + work["checker"]
    for index in (1, 2):
        ids = common + [item for step in work["steps"][:index] for row in step.values() for item in row]
        active = ledger.cost(ids)
        model_minutes = model_event["scalar_minutes"] * index if model_event is not None else None
        components = {"seed_bundle": work["seed_bundle"], "initial_forward": work["initial_forward"],
                      "checker": work["checker"]}
        components.update({key: [event for step in work["steps"][:index] for event in step[key]]
                           for key in ("transaction", "probes", "trials")})
        data.append({"checkpoint": index, "mechanics_event_ids": ids, "measured_mechanics_minutes": active,
                     "component_minutes": {key: ledger.cost(events) for key, events in components.items()},
                     "attempted_forward_evaluations": sum(len(components[key]) for key in ("initial_forward", "probes", "trials")),
                     "independent_checks": len(components["checker"]),
                     "verification_solves": sum(ledger.by_id[key]["mechanics_solves"] for key in components["checker"]),
                     "fees_usd": sum(ledger.by_id[key]["fees_usd"] for key in ids),
                     "model_event_ids": [model_event["event_id"]] * index if model_event else [],
                     "model_minutes": model_minutes, "cap": None if model_minutes is None else
                     settings["study"]["cap_multiplier"] * (active + model_minutes)})
    return {"status": "calibrated" if model_event is not None else "missing_aware_call",
            "caps": None if model_event is None else [row["cap"] for row in data],
            "workloads": data, "calibration": work}


def screen_task(out, task, settings, generator, physics, ledger, aware_event):
    bank = label_bank(out, task, generator, physics, ledger)
    accepted, misses, recoveries, checked_counts = 0, [set(), set()], [set(), set()], [0, 0]
    budget = None
    for draw_index, (geometry, eligible) in enumerate(draws(task, generator, "development")):
        if not eligible:
            append(out / "witnesses.jsonl", {"task": task, "draw_index": draw_index,
                   "geometry": geometry, "accepted": False, "reason": "development_family_or_geometry"})
            continue
        value, event = ledger.measure("witness", "independent", lambda: physics.independent(task, geometry), {"task": task})
        if value["status"] != "solved":
            append(out / "witnesses.jsonl", {"task": task, "draw_index": draw_index,
                   "geometry": geometry, "accepted": False, "reason": value["status"], "event_ids": [event["event_id"]]})
            continue
        target = np.array(value["response"])
        # Recheck witness attainability under exactly the same two-resolution acceptance guard.
        checked, verify_event = ledger.measure("witness", "guard", lambda: physics.verify(task, geometry, target), {"task": task})
        passing = checked["status"] == "verified_pass"
        target_id = f"dev-{task}-{accepted+1:02d}"
        append(out / "witnesses.jsonl", {"task": task, "draw_index": draw_index,
               "geometry": geometry, "accepted": passing, "target_id": target_id if passing else None,
               "checker": checked, "event_ids": [event["event_id"], verify_event["event_id"]]})
        if not passing:
            continue
        source = "catalogue" if accepted % 2 == 0 else "inverse_fit"
        scope = {"target_id": target_id, "task": task}
        bundle, prepared = ledger.measure("seed_preparation", "bundle", lambda: starts(task, target, bank, source), scope)
        append(out / "targets.jsonl", {**scope, "family": "development", "target": target.tolist()})
        append(out / "starts.jsonl", {**scope, "seed_source": source, "bundle": bundle,
                                      "hash": digest(bundle), "event_id": prepared["event_id"]})
        if budget is None:
            work = calibrate_repair(task, target_id, target, bundle, prepared["event_id"], physics, ledger, settings)
            budget = caps_from_work(work, settings, aware_event, ledger)
        caps = budget["caps"] or (None, None)
        reference = budget["workloads"][0]["component_minutes"]
        reserves = {"forward": reference["initial_forward"], "checker": reference["checker"]}
        base, replays = run_paths(out, task, target, target_id, bundle, prepared["event_id"], physics,
                                  ledger, {**settings, "reserves": reserves}, caps)
        for row in base:
            checked_counts[row["checkpoint"]-1] += row["checker"] is not None
            if row["status"] != "verified_pass":
                misses[row["checkpoint"]-1].add(target_id)
        for row in replays:
            if row["mechanics_recovered"]:
                recoveries[row["checkpoint"]-1].add(target_id)
        accepted += 1
        if accepted == settings["study"]["pilot_targets_per_task"]:
            break
    checkpoints = []
    for index, (miss, recovered) in enumerate(zip(misses, recoveries)):
        checkpoints.append({"checkpoint": index + 1, "scheduled": accepted, "checked": checked_counts[index],
                            "passes": accepted - len(miss), "misses": len(miss), "recovered": len(recovered),
                            "recovered_per_miss": len(recovered) / len(miss) if miss else None,
                            "recovered_per_scheduled": len(recovered) / accepted if accepted else None})
    return budget, {"accepted_witnesses": accepted, "checkpoints": checkpoints,
                    "status": "registered_caps" if budget["caps"] else "mechanics_only_no_cost_cap"}

def unit_forecast(units, precision, multiplier):
    partial = {}
    for task in TASKS:
        forward, checker = [units[task][kind]["event"] for kind in ("forward", "checker")]
        valid = (units[task]["forward"]["result"].get("converged") and
                  units[task]["checker"]["result"]["status"] == "solved")
        partial[task] = {"forward_active_minutes": forward["active_minutes"],
                         "checker_active_minutes": checker["active_minutes"],
                         "forward_cpu_seconds": forward["host_cpu_seconds"] + forward["solver_cpu_seconds"],
                         "checker_cpu_seconds": checker["host_cpu_seconds"] + checker["solver_cpu_seconds"],
                         "mechanics_solves": forward["mechanics_solves"] + checker["mechanics_solves"],
                         "eligible_cost_unit": bool(valid)}
    for row in precision["workloads"]:
        n = row["targets"] // 3
        counts = {"witness_checks": n, "canonical": 4*n, "anchor": 32, "deployment": 3*n, "replay_maximum": 2*n}
        row["per_task_scheduled"] = counts
        row["priced_cheap_task_witnesses_only"] = {
            task: {"active_minutes": multiplier*n*partial[task]["checker_active_minutes"],
                   "cpu_hours": multiplier*n*partial[task]["checker_cpu_seconds"]/3600}
            for task in ("cell", "linkage")
        }
        row["end_to_end_forecast"] = None
    return partial


def prepare(out):
    for name in LOGS:
        path = out / f"{name}.jsonl"
        if path.exists() and path.stat().st_size:
            # Preserve earlier observations on a deliberate rerun.
            index = 1
            while (out / f"{name}.earlier{index}.jsonl").exists():
                index += 1
            path.rename(out / f"{name}.earlier{index}.jsonl")
        path.touch()


def reference_work(settings, ledger, physics):
    units = {}
    for task in TASKS:
        geometry = REFERENCE_GEOMETRIES[task]
        units[task] = {}
        for name, operation in (("forward", physics.forward), ("checker", physics.independent)):
            result, event = ledger.measure("pilot_mechanics", name, lambda: operation(task, geometry), {"task": task})
            units[task][name] = {"result": result, "event": event}
    return units


def import_timing(bundle, models, ledger):
    if (bundle / "plan_sessions").is_dir():
        from .plan_transport import import_receipts
        return import_receipts(bundle, ledger)
    manifest = host_runner.load(bundle / "requests.json")
    preflight_path = bundle / "host_preflight.json"
    preflight = host_runner.load(preflight_path) if preflight_path.is_file() else {}
    isolated = host_runner.matches_preflight(bundle, manifest, preflight)
    sessions, threads = {}, set()
    failure = None
    for row in manifest["requests"]:
        request_id = row["request_id"]
        stem = bundle / "host_sessions" / request_id
        if not stem.with_suffix(".issued").is_file():
            continue
        if not stem.with_suffix(".json").is_file():
            shape = {"request_id": request_id, "model_calls": 1, "cost_missing": True}
            sessions[row["label"]] = shape
            failure = "A host launch has no returned runtime or audit record."
            continue
        result = host_runner.load(stem.with_suffix(".json"))
        raw = result["raw"]
        parsed = host_runner.audit_session(raw, row, host_runner.load(bundle / row["files"]["packet"]["name"]))
        admitted = (isolated and parsed == result["audit"] and result["version"] == models["cli_version"]
                    and result["config_sha256"] == manifest["config_sha256"] and result["fees_usd"] == 0
                    and result["request_id"] == request_id and result["effort"] == row["effort"]
                    and result["requested_model"] == row["model"]
                    and result["request_sha256"] == row["files"]["packet"]["sha256"]
                    and parsed["decision"] is not None and parsed["thread_id"] not in threads)
        if parsed["thread_id"]:
            threads.add(parsed["thread_id"])
        event = ledger.record("model_timing", row["label"], raw["elapsed_seconds"], 0,
                              {"request_id": request_id, "model_id": parsed["actual_model"], "effort": row["effort"]},
                              measurements={"model_calls": 1, "fees_usd": 0, "cli_cpu_seconds": raw["cli_cpu_seconds"],
                                            **{k: parsed[k] for k in ("input_tokens", "output_tokens", "cached_input_tokens")}})
        sessions[row["label"]] = {"request_id": request_id, "event": event, "admitted": admitted}
        if not admitted:
            failure = "A returned calibration session failed the isolation, model identifier or schema audit."
    count = len(sessions)
    if not isolated:
        failure = failure or "The pinned subscription CLI did not establish packet-only, tool-free isolation. See the host probe."
    elif count != len(manifest["requests"]):
        failure = failure or "The three registered subscription timing and recipe logs are pending."
    aware = sessions["aware"]["event"] if failure is None else None
    return aware, {"calls": count, "access": failure or "available", "isolation_pass": isolated, "samples": sessions}


def freeze_protocol(out, settings):
    components = ("harness", "packet", "model", "host_runner", "geometry", "controller", "airfoil",
                  "physics", "panel", "vortex_check", "lift_validation", "cell_forward",
                  "cell_check", "linkage", "targets", "pilot", "precision", "results", "fixtures",
                  "plan_transport", "plan_signin")
    record = {"version": "development-staged-checkpoint/2", "settings": settings,
              "decision_rule": "Two staged public caps. Only the higher cap governs private affordability.",
              "resolution_rule": "Freeze each precommitment before its action. Repair nominates the single bounded trial or "
                                 "the derivative-free trial with the smallest tolerance-scaled forward violation, ties in trial order. "
                                 "Restart designates the supplied alternate. Stop has no output.",
              "fallback": "Resolve eligible prior or designated output privately. On failed evaluation, malformed decision, timeout, "
                          "attempted tool use or private cutoff, carry the last eligible commitment. Explicit null clears it.",
              "scoring": "After sealing, each checkpoint charges its cumulative deployment prefix and its own independent check only.",
              "dependencies_sha256": hash_file(Path("requirements.txt")),
              "source_hashes": {name: hash_file(Path("inverse_repair") / f"{name}.py") for name in components}}
    record["protocol_hash"] = digest(record)
    write_json(out / "protocol_freeze.json", record)


def stage_costs(ledger):
    fields = ("active_minutes", "host_cpu_seconds", "solver_cpu_seconds", "cli_cpu_seconds", "gpu_seconds",
              "fees_usd", "model_calls", "mechanics_solves", "input_tokens", "output_tokens")
    stages = {}
    for name in sorted({event["stage"] for event in ledger.events}):
        entries = [event for event in ledger.events if event["stage"] == name]
        stages[name] = {field: sum(e[field] for e in entries if e.get(field) is not None) for field in fields}
        stages[name]["sessions_with_input_tokens"] = sum(e.get("input_tokens") is not None for e in entries)
        stages[name]["sessions_with_output_tokens"] = sum(e.get("output_tokens") is not None for e in entries)
    return stages


def forecast_registered(precision, settings, units, ledger, aware, model, budget):
    multiplier = settings["study"]["cap_multiplier"]
    partial = unit_forecast(units, precision, multiplier)
    for row in precision["workloads"]:
        n = row["targets"] // len(TASKS)
        operations = {}
        for task in TASKS:
            counts = row["per_task_scheduled"]
            # Price reference mechanics work at the registered two-step workload, then show
            # the cost components that remain unknown. These are reference scenarios, not maxima.
            calibration = budget["tasks"][task].get("calibration")
            if not calibration:
                continue
            events = budget["tasks"][task]["workloads"][1]["mechanics_event_ids"]
            cpu = sum(ledger.by_id[key]["host_cpu_seconds"] + ledger.by_id[key].get("solver_cpu_seconds", 0)
                      for key in events)
            bulk = budget["tasks"][task]["workloads"][1]["measured_mechanics_minutes"]
            counts_by_stage = {name: counts[name] for name in ("canonical", "anchor", "deployment", "replay_maximum")}
            checker = partial[task]
            operations[task] = {
                "accepted_witnesses": {"active_minutes": multiplier * n * checker["checker_active_minutes"],
                                       "cpu_hours": multiplier * n * checker["checker_cpu_seconds"] / 3600},
                "reference_episode_mechanics": {name: {"active_minutes": multiplier * count * bulk,
                                                        "cpu_hours": multiplier * count * cpu / 3600}
                                                for name, count in counts_by_stage.items()}}
        row["measured_unit_mechanics_forecast"] = operations
        row["model_forecast"] = None
        if aware is not None:
            event_list = [model["samples"][label]["event"] for label in ("aware", "blind")]
            row["model_forecast"] = {"active_minutes": multiplier * row["live_calls_maximum"]
                                     * mean(e["active_minutes"] for e in event_list), "incremental_fees_usd": 0}
        row["scenario_power"] = {name: plan_at_size(row["targets"], name, scenario)
                                 for name, scenario in precision["scenarios"].items()}
        row["end_to_end_forecast"] = None
        row["unpriced_inputs"] = ["author effort", "release", "frozen deployment policies and preparation",
                                  "rejected witnesses and deployment workload distribution"]
        if aware is None:
            row["unpriced_inputs"].append("approved subscription session latency")
    precision["pilot_informed_sensitivity"] = None
    precision["pilot_informed_sensitivity_reason"] = "Numerical and forced paths do not estimate paired agent discordance."
    precision["unit_cost_status"] = "Measured mechanics reference work only. Complete forecast and funded scale are pending."
    return partial


def plan_at_size(n, name, scenario):
    from .precision import power

    marginal = power(n, scenario["win"], scenario["loss"], scenario["margin"])
    certified = max(0., 2 * marginal - 1) if name.startswith("incumbent") else marginal
    return {"marginal": marginal, "certified": certified, "shortfall_from_80_percent": max(0., 0.8 - certified)}


def literature(out):
    old = Path("runs/dev/literature.md")
    previous = old.read_text(encoding="utf-8") if old.is_file() else ""
    retained = previous.split("The airfoil reference uses the official SU2")[0]
    if not retained:
        retained = ("# Comparison for the development screen\n\n"
                    "AirfoilAgent combines aerodynamic retrieval and sensitivity-guided optimization. AutoMS combines agent "
                    "coordination and numerical evolution. Yang and Wang show the value of feedback in periodic-cell search. "
                    "The guarded SIMP study demonstrates the value of recomputing residuals. AEI expects explicit engineering "
                    "knowledge and evaluation of engineering decision quality. "
                    "[AirfoilAgent](https://www.sciencedirect.com/science/article/pii/S1474034625011395) · "
                    "[AutoMS](https://arxiv.org/html/2603.27195) · [Periodic cells](https://arxiv.org/abs/2611.20480) · "
                    "[Guarded SIMP](https://arxiv.org/abs/2607.26382) · "
                    "[AEI scope](https://shop.elsevier.com/journals/advanced-engineering-informatics/1474-0346)\n\n")
    (out / "literature.md").write_text(retained +
        "The revised airfoil endpoint is attached-flow sectional lift at 3 degrees. The forward operator uses Hess–Smith "
        "source panels, while an independently assembled linear-vortex sheet verifies commitments at two resolutions. "
        "The accepted reference checks use analytic circulation and symmetry. Earlier drag convergence failures and their "
        "metered costs remain with the original pilot. The staged inviscid XFOIL polars provide a separate development "
        "cross-check for representative profiles. [NASA CST](https://www.nasa.gov/reference/openvsp-cross-sections/) · "
        "[MIT XFOIL](https://web.mit.edu/drela/Public/web/xfoil/)\n", encoding="utf-8")


def development(settings, seed, out, results):
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    stages = {}
    literature(out)
    prepare(out)
    stage = time.perf_counter()
    freeze_protocol(out, settings)
    ledger = Ledger(out, settings["study"].get("fee_minutes_per_dollar"))
    fixtures, _ = ledger.measure("validation_fixtures", "local", lambda: run_fixtures(settings["controller"]))
    write_json(out / "checkpoint_and_packet_fixtures.json", fixtures)
    stages["protocol_and_fixtures"] = (time.perf_counter() - stage) / 60

    stage = time.perf_counter()
    _, txn = ledger.measure("pilot_mechanics", "empty_transaction", lambda: ledger.cost(()))
    physics = Physics(settings, out / "mechanics")
    units = reference_work(settings, ledger, physics)
    reference = lift_validation.references(settings["airfoil"], ledger)
    write_json(out / "airfoil_references.json", reference)
    airfoil_eligible = (units["airfoil"]["forward"]["result"].get("converged", False)
                       and units["airfoil"]["checker"]["result"]["status"] == "solved")
    airfoil_ready = airfoil_eligible and reference["pass"]
    stages["instrument_validation"] = (time.perf_counter() - stage) / 60

    stage = time.perf_counter()
    bundle = out / "host"
    aware = None
    model = {"calls": 0, "access": "Airfoil instrument validation must pass."}
    if airfoil_ready:
        if not (bundle / "plan_sessions").is_dir():
            host_runner.export(bundle, settings["models"], REFERENCE_GEOMETRIES["linkage"],
                               units["linkage"]["forward"]["result"]["response"], settings["controller"]["radii"])
        cli = Path(settings["models"]["cli"])
        probe_path = bundle / "local_preflight.json"
        if cli.is_file() and not probe_path.exists():
            def probe_cli():
                result = host_runner.preflight(bundle.resolve(), cli)
                return {**result, "meter": {"cli_cpu_seconds": sum(r.get("cli_cpu_seconds") or 0 for r in result["runs"])}}
            probe, _ = ledger.measure("cli_isolation", "loopback_preflight", probe_cli)
            write_json(probe_path, probe)
        aware, model = import_timing(bundle, settings["models"], ledger)
        model["local_probe"] = str(probe_path) if probe_path.is_file() else None
    stages["subscription_isolation_and_timing"] = (time.perf_counter() - stage) / 60

    stage = time.perf_counter()
    streams = np.random.SeedSequence(seed).spawn(len(TASKS))
    budget = {"multiplier": settings["study"]["cap_multiplier"], "empty_transaction": txn["event_id"],
              "conversion_rate": settings["study"].get("fee_minutes_per_dollar"), "tasks": {},
              "cap_formula": "1.5 times measured seed bundle, initial forward, one or two reference decision steps, and one check"}
    screening = {}
    for task, stream in zip(TASKS, streams):
        if task != "airfoil" or airfoil_ready:
            budget["tasks"][task], screening[task] = screen_task(
                out, task, settings, np.random.default_rng(stream), physics, ledger, aware)
        else:
            budget["tasks"][task] = caps_from_work(None, settings, aware, ledger)
    stages["seed_preparation_calibration_and_screen"] = (time.perf_counter() - stage) / 60

    stage = time.perf_counter()
    precision = precision_forecast(settings["study"]["practical_margin"])
    partial = forecast_registered(precision, settings, units, ledger, aware, model, budget)
    qualified = aware is not None and any(row["recovered"] for task in screening.values() for row in task["checkpoints"])
    ceiling = [{"task": name, "checkpoint": row["checkpoint"]} for name, task in screening.items()
               for row in task["checkpoints"] if row["misses"] == 0]
    gate = {"status": "paused", "airfoil_reference_pass": reference["pass"],
            "airfoil_study_instruments_converged": airfoil_eligible, "fixtures": fixtures,
            "headroom_screen": screening, "model": model, "ceiling_cells": ceiling,
            "same_cap_recovery_demonstrated": qualified, "authorized_confirmation": False, "reason": []}
    if not airfoil_ready:
        gate["reason"].append("No qualifying independent airfoil instrument.")
    if aware is None:
        gate["reason"] += [model["access"], "Registered caps lack a measured subscription timing unit."]
    if not qualified:
        gate["reason"].append("The registered same-cap recovery gate awaits an affordable independently verified replay.")
    if ceiling:
        gate["reason"].append("At least one numerical screen cell reached a ceiling.")
    if not gate["reason"]:
        gate["reason"].append("The author must approve the measured resource allocation and confirmation analysis purpose.")
    stages["precision_forecast"] = (time.perf_counter() - stage) / 60
    history = Path("runs/dev/pilot_costs.json")
    historical = None
    if history.is_file():
        airfoil_events = [row for line in history.with_name("ledger.jsonl").read_text().splitlines()
                          if (row := json.loads(line)).get("task") == "airfoil"]
        historical = {"source": history.as_posix(), "totals": json.loads(history.read_text())["totals"],
                      "airfoil_attempts": {"event_ids": [row["event_id"] for row in airfoil_events],
                          "active_minutes": sum(row["active_minutes"] for row in airfoil_events),
                          "cpu_seconds": sum(row["host_cpu_seconds"] + row["solver_cpu_seconds"] for row in airfoil_events)}}
    costs = {"measured_units": partial, "mechanics_events": units, "model_timing": model,
             "empty_transaction": txn, "stages": stage_costs(ledger), "author_hours": None,
             "historical_pilot": historical}
    timing = {"command_active_wall_minutes": (time.perf_counter() - start) / 60, "stage_wall_minutes": stages,
              "metered_stage_active_minutes": {key: val["active_minutes"] for key, val in costs["stages"].items()},
              "recorded_council_wait_minutes": 0}
    for name, value in (("budget", budget), ("precision", precision), ("timing", timing), ("gate", gate),
                        ("engineering_schema", {"schema_version": 2, "rules": RULES, "bounds": BOUNDS,
                            "coordinates": NAMES, "menu": PRECONDITIONS,
                            "normalized_repair_radii": settings["controller"]["radii"],
                            "dispositions": DISPOSITIONS,
                            "guard": "For two converged resolutions, add the absolute difference to the fine error.",
                            "precedence": ["no_nomination", "over_cap_handoff", "independent disposition"]})):
        write_json(out / f"{name}.json", value)
    write_json(results.parent / "pilot_costs.json", costs)
    from .results import export

    export(out, results)
    return gate
