"""Register, run and audit the exploratory five-target development comparison."""
import argparse
import json
import math
import time
import tomllib
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from . import development_selector, scored_transport as transport
from .fixtures import run_fixtures
from .frozen_surrogate import evaluate_head, lines, sha
from .harness import Ledger, digest, trajectory
from .model import DECISION_SCHEMA, INSTRUCTIONS
from .packet import maximum, residual
from .physics import Physics
from .plan_transport import API, check_record, load, rows, write


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "runs/dev-v2"
DEST = PILOT / "five_target"
SCHEDULE = (
    ("dev-airfoil-02", "aware", "blind"), ("dev-airfoil-03", "blind", "aware"),
    ("dev-cell-01", "aware", "blind"), ("dev-cell-02", "blind", "aware"),
    ("dev-linkage-03", "aware", "blind"),
)
CONTROLS = ("numerical", "learned", "frozen_forward_surrogate")
ARMS = ("aware", "blind", *CONTROLS)
SOURCE_FILES = ("targets.jsonl", "starts.jsonl", "budget.json", "ledger.jsonl", "seed_labels.jsonl",
                "handoffs.jsonl", "decisions.jsonl", "replay.jsonl", "protocol_freeze.json",
                "surrogate/frozen.json", "surrogate/training.jsonl", "surrogate/costs.json",
                "host/requests.json")


def settings():
    with (ROOT / "study.toml").open("rb") as file:
        return tomllib.load(file)


def calibration():
    bundle = PILOT / "host"
    return {row["label"]: check_record(bundle, row)[0] for row in rows(bundle)}


def registration():
    config = settings()
    if (config["models"]["repair"], config["models"]["repair_effort"]) != (transport.MODEL, transport.EFFORT):
        raise ValueError("Registered model or effort changed")
    receipts = calibration()
    budget = load(PILOT / "budget.json")["tasks"]
    targets = {r["target_id"]: r for r in lines(PILOT / "targets.jsonl")}
    starts = {r["target_id"]: r for r in lines(PILOT / "starts.jsonl")}
    plan = []
    for ident, *order in SCHEDULE:
        target, start = targets[ident], starts[ident]
        task = target["task"]
        caps = budget[task]["caps"]
        if target["family"] != "development" or not 0 < caps[0] < caps[1]:
            raise ValueError("Invalid development target or calibrated caps")
        plan.append({"target_id": ident, "task": task, "arm_order": order, "seed_source": start["seed_source"],
                     "bundle_hash": start["hash"], "public_caps_minutes": caps})
    surrogate = load(PILOT / "surrogate/frozen.json")
    source = {name: sha(PILOT / name) for name in SOURCE_FILES}
    for item in receipts.values():
        path = f"host/plan_sessions/{item['request_id']}.json"
        source[path] = sha(PILOT / path)
    if (surrogate["training_sha256"] != source["surrogate/training.jsonl"]
            or surrogate["shared_pilot_labels_sha256"] != source["seed_labels.jsonl"]
            or surrogate["receipt_sha256"] != source["host/plan_sessions/dev-v2-timing-recipe.json"]):
        raise ValueError("Frozen surrogate provenance failed")
    return {"transport": transport.VERSION, "model": transport.MODEL, "effort": transport.EFFORT,
            "timeout_seconds": config["models"]["timeout_seconds"], "maximum_issued_decisions": 20,
            "fee_basis": "ChatGPT subscription", "incremental_fees_usd": 0,
            "fresh_context": "one new stateless HTTP request and clean client per issued decision",
            "deadline": "monotonic process lifetime including streamed reads, with termination at deadline",
            "adjudication": "unchanged common trajectory and independent checker, exact model and effort, one valid structured decision",
            "cost": "measured serialized policy wall time including transport; shared aware reference reserve; only high cap controls dispatch",
            "decision_reserve_minutes": receipts["aware"]["elapsed_seconds"] / 60,
            "target_selection": "exploratory, includes three observed same-start recovery cases; opposite seed order within airfoils and cells",
            "episodes": plan, "controls": list(CONTROLS), "source_sha256": source,
            "settings_sha256": sha(ROOT / "study.toml"), "instructions_hash": digest(INSTRUCTIONS),
            "schema_hash": digest(DECISION_SCHEMA),
            "code_sha256": {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}


def register():
    from .scored_fixtures import run as transport_fixtures

    DEST.mkdir(exist_ok=True)
    candidate = registration()
    path = DEST / "plan.json"
    if path.exists():
        return preflight()
    if (DEST / "run.started").exists():
        raise ValueError("Scored run already started")
    start, cpu = time.perf_counter(), time.process_time()
    with threadpool_limits(limits=1):
        common = run_fixtures(settings()["controller"])
        fixtures = transport_fixtures(DEST)
        before, fit_cpu = time.perf_counter(), time.process_time()
        selector = development_selector.fit(*(lines(PILOT / f"{name}.jsonl")
                                             for name in ("decisions", "handoffs", "replay")),
                                            {r[0] for r in SCHEDULE})
        fit = {"active_minutes": (time.perf_counter() - before) / 60,
               "host_cpu_seconds": time.process_time() - fit_cpu}
    write(DEST / "fixtures.json", {"common": common, "scored_transport": fixtures, "live_model_calls": 0})
    write(DEST / "selector.json", selector)
    write(DEST / "preparation.json", {"wall_minutes": (time.perf_counter() - start) / 60,
          "host_cpu_seconds": time.process_time() - cpu, "selector_fit": fit, "author_hours": None})
    candidate.update(fixtures_sha256=sha(DEST / "fixtures.json"), selector_sha256=sha(DEST / "selector.json"))
    write(path, candidate)
    return preflight()


def preflight():
    plan = load(DEST / "plan.json")
    expected = registration()
    expected.update(fixtures_sha256=sha(DEST / "fixtures.json"), selector_sha256=sha(DEST / "selector.json"))
    if plan != expected or load(DEST / "fixtures.json")["scored_transport"]["passed"] is not True:
        raise ValueError("Frozen development registration or fixtures changed")
    return plan


def _episode(row, arm, plan, config, policy=None):
    task, ident = row["task"], row["target_id"]
    brief, = [r for r in lines(PILOT / "targets.jsonl") if r["target_id"] == ident]
    start, = [r for r in lines(PILOT / "starts.jsonl") if r["target_id"] == ident]
    bundle = start["bundle"]
    if digest(bundle) != row["bundle_hash"]:
        raise ValueError("Seed bundle differs from registration")
    source, = [r for r in lines(PILOT / "ledger.jsonl") if r["event_id"] == start["event_id"]]
    dest = DEST / "episodes" / (ident + "." + arm)
    dest.mkdir(parents=True, exist_ok=True)
    sealed = dest / "sealed.json"
    if sealed.is_file():
        return
    target = np.array(brief["target"])
    scope = {"task": task, "target_id": ident, "arm": arm, "seed_source": bundle[0][0],
             "bundle_hash": start["hash"]}
    ledger = Ledger(dest)
    seed = ledger.record("development_deployment", "shared_seed_preparation", 60 * source["active_minutes"],
                         source["host_cpu_seconds"], {**scope, "source_pilot_event": source["event_id"]})
    prefix = [seed["event_id"]]
    if arm == "frozen_forward_surrogate":
        def rank():
            head = load(PILOT / "surrogate/frozen.json")["heads"][task]
            bank = [r["geometry"] for r in lines(PILOT / "seed_labels.jsonl") if r["task"] == task
                    and r["forward"].get("converged") and r["forward"].get("operable", True)]
            predictions = evaluate_head(task, head, bank)
            index = min(range(len(bank)), key=lambda i: maximum(task, residual(task, predictions[i], target)))
            inverse, = [g for name, g in bundle if name == "inverse_fit"]
            return [("surrogate_rank", bank[index]), ("inverse_fit", inverse)]
        bundle, event = ledger.measure("development_deployment", "surrogate_rank", rank, scope)
        scope.update(seed_source=bundle[0][0], bundle_hash=digest(bundle))
        prefix.append(event["event_id"])
    reference = load(PILOT / "budget.json")["tasks"][task]["workloads"][0]["component_minutes"]
    reserves = {"forward": reference["initial_forward"], "checker": reference["checker"]}
    if arm in ("aware", "blind"):
        reserves["decision"] = plan["decision_reserve_minutes"]
        selected = lambda packet: policy(packet, dest, reserves)
    elif arm == "learned":
        selected = development_selector.policy(load(DEST / "selector.json"), config["controller"])
    else:
        selected = None
    physics = Physics(config, dest)
    decisions, handoffs = trajectory(task, target, bundle, row["public_caps_minutes"], config["controller"],
        selected, lambda g: physics.forward(task, g), lambda g: physics.verify(task, g, target),
        ledger, scope, blind=arm == "blind", reserves=reserves, seed_events=prefix)
    write(sealed, {"decisions": decisions, "handoffs": handoffs, "ledger": ledger.events})


def controls():
    plan = preflight()
    if (DEST / "run.started").exists():
        raise ValueError("Scored run already started")
    config = settings()
    with threadpool_limits(limits=1):
        for row in plan["episodes"]:
            for arm in CONTROLS:
                _episode(row, arm, plan, config)
    return report(plan)


def run(session, token):
    """Host entry point. The worker may run fixtures and controls only."""
    plan = preflight()
    response = session.get(API + "/models", headers={"Authorization": "Bearer " + token},
                           timeout=30, allow_redirects=False)
    response.raise_for_status()
    available = any(item.get("slug") == transport.MODEL and item.get("visibility") == "list"
                    for item in response.json()["models"])
    if not available:
        raise ValueError("Pinned development model is unavailable")
    controls()
    plan_hash = digest(plan)
    with (DEST / "run.started").open("x", encoding="ascii") as marker:
        marker.write(plan_hash)
    seen = {r["response"]["id"] for r in calibration().values()}
    issued, integrity_failure = 0, False

    def dispatch(packet, directory, reserves):
        nonlocal issued, integrity_failure
        if issued >= plan["maximum_issued_decisions"] or integrity_failure:
            raise RuntimeError("Registered issuance bound reached")
        index = packet["decision_index"]
        stem = directory / f"d{index}"
        request = transport.request_body(packet)
        request_id = directory.name + f".d{index}"
        with stem.with_suffix(".issued").open("x", encoding="utf-8") as file:
            json.dump({"request_id": request_id, "plan_hash": plan_hash, "request": request,
                       "request_hash": digest(request)}, file, allow_nan=False)
        issued += 1
        clean = type(session)()
        clean.trust_env = False
        receipt = transport.exchange(clean, token, request, stem, plan["timeout_seconds"])
        verdict = receipt["audit"]
        ident = verdict["response_id"]
        duplicate = isinstance(ident, str) and ident in seen
        if isinstance(ident, str):
            seen.add(ident)
        mismatch = verdict["actual_model"] not in (None, transport.MODEL) or verdict["actual_effort"] not in (
            None, transport.EFFORT)
        if duplicate or mismatch:
            integrity_failure = True
            reserves["decision"] = float("inf")
            verdict.update(decision=None, invalid_output=True)
        write(stem.with_suffix(".receipt.json"), {"request_id": request_id, "plan_hash": plan_hash,
              "request_hash": digest(request), "duplicate_response_id": duplicate, **receipt})
        meter_keys = ("input_tokens", "output_tokens", "cached_input_tokens", "actual_model", "actual_effort")
        return {**verdict, "meter": {"model_calls": 1, "fees_usd": 0, "request_id": request_id,
                "isolation_config_hash": plan_hash, "model_id": transport.MODEL, "effort": transport.EFFORT,
                "client_worker_cpu_seconds": receipt["worker_cpu_seconds"],
                **{key: verdict[key] for key in meter_keys}}}

    start = time.perf_counter()
    try:
        with threadpool_limits(limits=1):
            for row in plan["episodes"]:
                for arm in row["arm_order"]:
                    _episode(row, arm, plan, settings(), dispatch)
                    if integrity_failure:
                        raise ValueError("Subscription model or response identity failed audit")
    finally:
        write(DEST / "execution.json", {"host_wall_minutes": (time.perf_counter() - start) / 60,
              "issued_this_run": issued, "integrity_failure": integrity_failure})
        report(plan)


def report(plan=None):
    plan = plan or preflight()
    expected = [(r["target_id"], arm) for r in plan["episodes"] for arm in ARMS]
    all_rows = {"decisions": [], "handoffs": [], "ledger": []}
    completed = []
    requests = []
    for target_id, arm in expected:
        key = target_id + "." + arm
        directory = DEST / "episodes" / key
        requests.extend(directory.glob("*.issued"))
        sealed = directory / "sealed.json"
        if not sealed.is_file():
            continue
        completed.append((target_id, arm))
        episode = load(sealed)
        event_cost = {r["event_id"]: r["scalar_minutes"] for r in episode["ledger"]}
        for name, entries in episode.items():
            for entry in entries:
                for field in ("event_ids", "prefix_event_ids"):
                    if field in entry:
                        if field == "event_ids" and not math.isclose(entry["deployment_minutes"],
                                sum(event_cost[i] for i in dict.fromkeys(entry[field])), abs_tol=1e-12):
                            raise ValueError("Checkpoint cost did not reconcile")
                        entry[field] = [key + ":" + value for value in entry[field]]
                for field in ("event_id", "decision_event"):
                    if field in entry:
                        entry[field] = key + ":" + entry[field]
                all_rows[name].append(entry)
    event_ids = {r["event_id"]: r for r in all_rows["ledger"]}
    decision_rows = [r for r in all_rows["decisions"] if r["arm"] in ("aware", "blind")]
    metered = {event_ids[r["decision_event"]]["request_id"]: r for r in decision_rows}
    seen = {r["response"]["id"] for r in calibration().values()}
    request_report = []
    order = {key: index for index, key in enumerate(
        (row["target_id"], arm) for row in plan["episodes"] for arm in row["arm_order"])}
    requests.sort(key=lambda path: (order[tuple(path.parent.name.split("."))], path.name))
    if len(requests) > plan["maximum_issued_decisions"] or len(metered) != len(decision_rows):
        raise ValueError("Model issuance count failed audit")
    for path in requests:
        issued = load(path)
        request = issued["request"]
        request_id = issued["request_id"]
        request_hash = digest(request)
        packet = json.loads(request["input"][0]["content"])
        if (request_id != path.parent.name + "." + path.stem or issued["plan_hash"] != digest(plan)
                or issued["request_hash"] != request_hash or transport.request_body(packet) != request):
            raise ValueError("Issued request did not match frozen transport")
        receipt_path = path.with_suffix(".receipt.json")
        if not receipt_path.is_file():
            request_report.append({"request_id": request_id, "status": "missing_receipt"})
            continue
        receipt = load(receipt_path)
        verdict = receipt["audit"]
        events, partial = transport.read_events(path.with_suffix(".events.jsonl"))
        recalc = transport.audit(events, request, verdict["timed_out"], verdict["transport_error"])
        ident = recalc["response_id"]
        duplicate = isinstance(ident, str) and ident in seen
        if isinstance(ident, str):
            seen.add(ident)
        mismatch = recalc["actual_model"] not in (None, transport.MODEL) or recalc["actual_effort"] not in (
            None, transport.EFFORT)
        if duplicate or mismatch:
            recalc.update(decision=None, invalid_output=True)
        decision = metered.pop(request_id, None)
        if (receipt["request_id"] != request_id or receipt["plan_hash"] != digest(plan)
                or receipt["request_hash"] != request_hash or verdict != recalc or receipt["partial_event"] != partial
                or receipt["event_count"] != len(events) or receipt["duplicate_response_id"] != duplicate
                or not math.isfinite(receipt["elapsed_seconds"]) or receipt["elapsed_seconds"] < 0
                or decision is not None and (decision["packet_hash"] != digest(packet)
                    or decision["public_checkpoint_cap"] != packet["public_checkpoint_cap"]
                    or event_ids[decision["decision_event"]]["active_minutes"] * 60 + 1e-9 < receipt["elapsed_seconds"]
                    or decision["choice"] is not None and decision["choice"] != verdict["decision"])):
            raise ValueError("Receipt or decision accounting failed audit")
        request_report.append({"request_id": request_id, "status": "unsealed_episode" if decision is None else
                               decision["failure"] or "accepted", "transport_elapsed_seconds": receipt["elapsed_seconds"],
                               **{k: verdict[k] for k in ("actual_model", "actual_effort", "input_tokens", "output_tokens",
                                                         "cached_input_tokens")}})
    if metered:
        raise ValueError("Metered decisions lack an issuance record")
    summary = _summary(plan, all_rows, completed, request_report)
    for name, entries in all_rows.items():
        path = DEST / (name + ".jsonl")
        temp = path.with_suffix(".jsonl.tmp")
        temp.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in entries), encoding="utf-8")
        temp.replace(path)
    write(DEST / "scores.json", summary)
    return summary


def _summary(plan, logs, completed, requests):
    result = {"purpose": "exploratory development", "held_out_opened": False, "scheduled_targets": len(plan["episodes"]),
              "allocation": dict(Counter(row["task"] for row in plan["episodes"])),
              "request_audit": requests, "issued_model_decisions": len(requests),
              "missing_episodes": len(plan["episodes"]) * len(ARMS) - len(completed), "checkpoints": {}}
    result["status"] = "complete" if result["missing_episodes"] == 0 else "incomplete"
    result["deployment_costs"] = {}
    for arm in ARMS:
        events = [row for row in logs["ledger"] if row["arm"] == arm]
        issued = [r for r in requests if r["request_id"].split(".")[1] == arm]
        costs = {name: sum(r.get(name) or 0 for r in events) for name in (
            "active_minutes", "scalar_minutes", "host_cpu_seconds", "client_worker_cpu_seconds", "gpu_seconds",
            "fees_usd", "mechanics_solves")}
        costs.update(model_calls=len(issued), model_decision_outcomes=dict(Counter(r["status"] for r in issued)),
                     forward_evaluations=sum(r["kind"] in ("initial_forward", "restart_forward", "trial", "probe") for r in events),
                     finite_difference_evaluations=sum(r["kind"] == "probe" for r in events),
                     independent_solves=sum(r.get("mechanics_solves", 0) for r in events if r["kind"] == "checker"))
        for field in ("input_tokens", "output_tokens", "cached_input_tokens"):
            values = [r[field] for r in issued if r.get(field) is not None]
            costs[field] = sum(values) if values or not issued else None
            costs["sessions_with_" + field] = len(values)
        result["deployment_costs"][arm] = costs
    decisions = {(r["target_id"], r["arm"], r["decision_index"]): r for r in logs["decisions"]}
    for index in (1, 2):
        checkpoint = {}
        result["checkpoints"][str(index)] = checkpoint
        by_pair = {(r["target_id"], r["arm"]): r for r in logs["handoffs"] if r["checkpoint"] == index}
        for arm in ARMS:
            records = [r for (_, label), r in by_pair.items() if label == arm]
            checked = [r for r in records if r["checker"] is not None]
            costs = [r["deployment_minutes"] for r in records]
            counts = dict(Counter(r["status"] for r in records))
            checkpoint[arm] = {"scheduled": len(plan["episodes"]), "scored": len(records), "checked": len(checked),
                "verified": counts.get("verified_pass", 0), "outcomes": counts,
                "independent_failures": sum(r["checker"]["status"] != "verified_pass" for r in checked),
                "nominal_passes_rejected": sum(r["forward_pass"] and r["checker"]["status"] != "verified_pass" for r in checked),
                "median_deployment_minutes": median(costs) if costs else None,
                "deployment_minutes_iqr": np.quantile(costs, [.25, .75]).tolist() if costs else None,
                "by_task": {task: {"scheduled": result["allocation"][task],
                    "scored": sum(r["task"] == task for r in records),
                    "verified": sum(r["task"] == task and r["status"] == "verified_pass" for r in records)}
                    for task in result["allocation"]}}
        contrasts = {}
        for other in ("blind", "numerical", "learned"):
            joined = [(by_pair[r["target_id"], "aware"], by_pair[r["target_id"], other]) for r in plan["episodes"]
                      if (r["target_id"], "aware") in by_pair and (r["target_id"], other) in by_pair]
            if not joined:
                continue
            outcomes = Counter((a["status"] == "verified_pass", b["status"] == "verified_pass") for a, b in joined)
            task_differences = {task: [] for task in result["allocation"]}
            discordances = []
            for a, b in joined:
                ident = a["target_id"]
                delta = int(a["status"] == "verified_pass") - int(b["status"] == "verified_pass")
                task_differences[a["task"]].append(delta)
                if not delta:
                    continue
                trace = {"target_id": ident, "task": a["task"], "aware_outcome": a["status"],
                         "other_outcome": b["status"], "disagreement": "NO_JOINT_DISAGREEMENT"}
                shared = None
                for step in range(1, index + 1):
                    day = decisions.get((ident, "aware", step))
                    peer = decisions.get((ident, other, step))
                    if not day or not peer:
                        continue
                    if day["shared_residual"] == peer["shared_residual"]:
                        shared = day["shared_residual"]
                    if not day["choice"] or not peer["choice"] or day["choice"]["action"] == peer["choice"]["action"]:
                        continue
                    trace.update(disagreement="JOINT_ACTION_DIFFERENCE", decision_index=step,
                                 aware_action=day["choice"]["action"], other_action=peer["choice"]["action"],
                                 aware_evidence_status=day["evidence_status"], other_evidence_status=peer["evidence_status"])
                    break
                trace["evaluator_shared_residual"] = shared if shared is not None else "ABSENT"
                discordances.append(trace)
            task_means = [float(np.mean(values)) for values in task_differences.values() if values]
            contrasts[other] = {"paired": len(joined), "wins": outcomes[True, False], "losses": outcomes[False, True],
                                "both_pass": outcomes[True, True], "both_fail": outcomes[False, False],
                                "target_pooled_gain_percentage_points": 100 * (outcomes[True, False] - outcomes[False, True]) / len(joined),
                                "task_balanced_gain_percentage_points": 100 * float(np.mean(task_means))
                                if len(joined) == len(plan["episodes"]) else None, "discordances": discordances}
        checkpoint["aware_contrasts"] = contrasts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fixtures", "controls", "audit"))
    args = parser.parse_args()
    if args.command == "fixtures":
        from .scored_fixtures import run as transport_fixtures

        with threadpool_limits(limits=1):
            print(json.dumps({"common": run_fixtures(settings()["controller"]),
                              "scored_transport": transport_fixtures(PILOT)}, indent=2))
    else:
        result = controls() if args.command == "controls" else report()
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
