"""Registered checkpoint, matched-outcome and cost summaries."""
from collections import Counter, defaultdict
import json
from math import isclose
from pathlib import Path
from statistics import mean, median, quantiles
import time

from inverse_repair.frozen_surrogate import lines, sha
from inverse_repair.geometry import TASKS
from inverse_repair.harness import digest
from inverse_repair.packet import maximum
from inverse_repair.pilot import DISPOSITIONS, METRICS
from inverse_repair.precision import paired
import numpy as np

from . import design
from .io import load, save


FORWARDS = {"initial_forward", "restart_forward", "probe", "trial"}
OUTCOMES = tuple(DISPOSITIONS)
EVIDENCE = ("PRESENT", "MASKED", "ABSENT", "INVALID")
CONTRASTS = ("numerical", "learned", "blind")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def count(rows, get, names=()):
    return {**dict.fromkeys(names, 0), **Counter(map(get, rows))}


def pair_counts(aware, control):
    a, b = Counter(zip(aware, control)), len(aware)
    return {"wins": a[True, False], "losses": a[False, True], "both_pass": a[True, True],
            "both_fail": a[False, False], "paired_targets": b,
            "gain_points": 100 * (a[True, False] - a[False, True])/b if b else None}


def passed(row):
    return row["status"] == "verified_pass"


def yields(rows):
    categories = count(rows, lambda row: row["status"], OUTCOMES)
    checked = [row for row in rows if row["checker"] is not None]
    failed = sum(row["checker"]["status"] != "verified_pass" for row in checked)
    nominal = [row for row in checked if row["forward_pass"]]
    rejected = sum(row["checker"]["status"] != "verified_pass" for row in nominal)
    return {"scheduled": len(rows), "verified": categories["verified_pass"],
            "verified_rate": ratio(categories["verified_pass"], len(rows)), "outcomes": categories,
            "checked": len(checked), "independent_failures": failed,
            "independent_failure_rate": ratio(failed, len(checked)),
            "nominal_forward_passes_checked": len(nominal), "nominal_forward_passes_rejected": rejected}


def totals(events):
    costs = {field: sum(row.get(field) or 0 for row in events) for field in
             ("scalar_minutes", "active_minutes", "host_cpu_seconds", "gpu_seconds", "fees_usd",
              "client_worker_cpu_seconds", "solver_cpu_seconds", "model_calls")}
    costs["cost_incomplete_events"] = sum(row.get("cost_incomplete", False) for row in events)
    calls = [row for row in events if row.get("model_calls")]
    for field in ("input_tokens", "output_tokens", "cached_input_tokens", "client_worker_cpu_seconds"):
        available = [row[field] for row in calls if row.get(field) is not None]
        costs[field + "_sessions"] = len(available)
        costs[field] = sum(available) if available else (None if calls else 0)
    costs["solves_by_task"] = {task: {
        "attempted_forward_evaluations": sum(row["kind"] in FORWARDS for row in events if row.get("task") == task),
        "forward_solves": sum(row.get("mechanics_solves", 0) for row in events
                              if row.get("task") == task and row["kind"] in FORWARDS),
        "independent_solves": sum(row.get("mechanics_solves", 0) for row in events
                                  if row.get("task") == task and row["kind"] in
                                  ("checker", "witness_check", "witness_independent")),
        "independent_checks": sum(row["kind"] in ("checker", "witness_check") for row in events
                                  if row.get("task") == task),
        "finite_difference_evaluations": sum(row["kind"] == "probe" for row in events if row.get("task") == task)}
        for task in TASKS}
    return costs


def dispersion(rows):
    times = [row["deployment_minutes"] for row in rows]
    if not times:
        return {"median_minutes": None, "iqr_minutes": None}
    quartiles = quantiles(times, n=4, method="inclusive") if len(times) > 1 else [times[0]] * 3
    return {"median_minutes": median(times), "iqr_minutes": quartiles[2] - quartiles[0],
            "quartile_minutes": [quartiles[0], quartiles[2]]}


def verify_checkpoint(rows, events):
    first, second = rows
    if [r["checkpoint"] for r in rows] != [1, 2]:
        raise ValueError("Missing or unordered checkpoint")
    p1, p2 = [r["prefix_event_ids"] for r in rows]
    if p2[:len(p1)] != p1:
        raise ValueError("Checkpoint prefixes are not nested")
    for row in rows:
        ids = row["event_ids"]
        if len(ids) != len(set(ids)) or any(key not in events for key in ids):
            raise ValueError("Missing or duplicate checkpoint event")
        total = sum(events[key]["scalar_minutes"] for key in ids)
        check = [key for key in ids if events[key]["kind"] == "checker"]
        if (len(check) != int(row["checker"] is not None) or ids != [*row["prefix_event_ids"], *check]
            or not isclose(total, row["deployment_minutes"], rel_tol=1e-12, abs_tol=1e-14)):
            raise ValueError("Checkpoint ledger attribution does not reconcile")
        if row["geometry_hash"] != (digest(row["geometry"]) if row["geometry"] is not None else None):
            raise ValueError("Nomination geometry hash does not reconcile")
        expected = ("no_nomination" if row["geometry"] is None else
                    "over_cap_handoff" if total > row["cap"] else
                    row["checker"]["status"] if row["checker"] is not None else "unresolved_verification")
        if row["status"] != expected:
            raise ValueError("Checkpoint disposition does not reconcile")


def annotations(result, decisions, replay):
    def action(record):
        if record is None or record["choice"] is None:
            return None
        return record["choice"]["action"]

    def semantics(record):
        if record is None:
            return None
        selected = record["choice"] or {}
        return [selected.get("action"), selected.get("parameters")]

    def category(value):
        if value is None:
            return "failed_decision"
        return "repair" if value.startswith("repair") else value

    output = []
    for row in result:
        if row["arm"] != "aware" or not row["canonical"]:
            continue
        checkpoint, target = row["checkpoint"], row["target_id"]
        for arm in CONTRASTS:
            other = result.find(target, design.CANONICAL, arm, checkpoint)
            if passed(row) == passed(other):
                continue
            entries = [{d["decision_index"]: d for d in decisions[target, design.CANONICAL, p]
                        if d["decision_index"] <= checkpoint} for p in ("aware", arm)]
            last_shared = match = None
            for index in sorted(entries[0].keys() & entries[1].keys()):
                left, right = [table[index] for table in entries]
                if left["shared_residual"] and left["shared_residual"] == right["shared_residual"]:
                    last_shared = left["shared_residual"]
                if action(left) is not None and action(right) is not None and semantics(left) != semantics(right):
                    match = (index, left, right)
                    break
            residual_pattern = "ABSENT"
            if last_shared is not None:
                error = min(maximum(row["task"], np.array(r)) for r in last_shared.values())
                residual_pattern = "within_forward_tolerances" if error <= 1 else "outside_forward_tolerances"
            index, first, second = match or (None, None, None)
            chosen = [action(first), action(second)]
            output.append({"target_id": target, "task": row["task"], "family": row["family"],
                "checkpoint": checkpoint, "contrast": arm, "winner": "aware" if passed(row) else arm,
                "outcomes": {"aware": row["status"], arm: other["status"]},
                "first_joint_disagreement": index if match else "NO_JOINT_DISAGREEMENT",
                "actions": {"aware": chosen[0], arm: chosen[1]},
                "action_categories": ([category(value) for value in chosen] if match else
                                      ["NO_JOINT_DISAGREEMENT", "NO_JOINT_DISAGREEMENT"]),
                "evidence": {policy: {"reference": (record["choice"] or {}).get("evidence") if record else None,
                                      "status": record["evidence_status"] if record else "ABSENT"}
                             for policy, record in zip(("aware", arm), (first, second))},
                "last_shared_residual": last_shared if last_shared is not None else "ABSENT",
                "residual_pattern": residual_pattern,
                "prespecified_replays": {name: replay[target, checkpoint, name]["state"] for name in design.REPLAY}})
    return output


class Handoffs:
    def __init__(self, rows):
        self.rows = rows
        self.index = {(x["target_id"], x["repeat_seed"], x["arm"], x["checkpoint"]): x for x in rows}
        if len(self.rows) != len(self.index):
            raise ValueError("Duplicate episode checkpoint")

    def __iter__(self):
        return iter(self.rows)

    def find(self, target, seed, arm, checkpoint):
        return self.index[target, seed, arm, checkpoint]


def preparation():
    ledger = lines(design.PILOT / "ledger.jsonl")
    old = design.ROOT / "runs/dev/airfoil_retest"
    historic = old.parent / "ledger.jsonl"
    historical = [row for row in lines(historic) if row.get("task") == "airfoil"
                  and row["stage"] in ("failed_cfd_preflight", "airfoil_reference", "pilot_mechanics")]
    return {"revised_pilot_stages": {stage: totals([r for r in ledger if r["stage"] == stage])
                 for stage in sorted({r["stage"] for r in ledger})},
            "surrogate": load(design.PILOT / "surrogate/costs.json"),
            "selector": load(design.PILOT / "five_target/preparation.json"),
            "five_target_exploratory": totals(lines(design.PILOT / "five_target/ledger.jsonl")),
            "historical_rans": {"path": str(old.relative_to(design.ROOT)),
                                "ledger": str(historic.relative_to(design.ROOT)), "cost": totals(historical)},
            "build_author_hours": None, "release_author_hours": None, "gpu_allocated": False}


def summarize(study, handoffs, decision_rows, replays, ledger, complete):
    results = Handoffs(handoffs)
    by_decision = defaultdict(list)
    for row in decision_rows:
        by_decision[row["target_id"], row["repeat_seed"], row["arm"]].append(row)
    replay_index = {(r["target_id"], r["checkpoint"], r["first_action"]): r for r in replays}
    target_rows = list(study.targets.values())
    scopes = {"overall": target_rows}
    scopes.update({f"task/{task}": [r for r in target_rows if r["task"] == task] for task in TASKS})
    scopes.update({f"family/{task}/{family}": [r for r in target_rows if r["task"] == task and r["family"] == family]
                   for task in TASKS for family in design.FAMILIES[task]})
    scopes.update({f"start/{source}": [r for r in target_rows if r["seed_source"] == source]
                   for source in ("catalogue", "inverse_fit")})
    by_id = {e["event_id"]: e for e in ledger}
    summaries, contrasts, recoverability = {}, {}, {}
    setup = preparation()
    pilot_labels = setup["revised_pilot_stages"]["pilot_seed_labels"]["active_minutes"]
    learn_setup = pilot_labels + setup["selector"]["selector_fit"]["active_minutes"]
    surrogate_setup = pilot_labels + sum(setup["surrogate"][field] / 60
                                        for field in ("recipe_seconds", "additional_label_seconds", "fit_seconds"))
    for scope, targets in scopes.items():
        ids = [row["target_id"] for row in targets]
        summaries[scope], contrasts[scope], recoverability[scope] = {}, {}, {}
        for index in (1, 2):
            cap, table = str(index), {}
            for arm in (*design.MATCHED, *design.DEPLOYMENT):
                cells = [results.find(ident, design.CANONICAL, arm, index) for ident in ids]
                event_ids = list(dict.fromkeys(key for row in cells for key in row["event_ids"]))
                issued = [d for ident in ids for d in by_decision[ident, design.CANONICAL, arm]
                          if d["decision_index"] <= index]
                arm_setup = (surrogate_setup if arm == "frozen_forward_surrogate" else
                             learn_setup if arm == "learned" else 0 if arm == "cold_start_classical" else pilot_labels)
                table[arm] = {**yields(cells), **dispersion(cells), "prefix_cost": totals([by_id[k] for k in event_ids]),
                              "issued_decisions": len(issued), "decision_failures": count(issued, lambda d: d["failure"]
                                    or "valid", ("valid", "attempted_tool_use", "timed_out", "invalid_output")),
                              "observed_primary_sources": count(cells, lambda row: row["seed_source"]),
                              "mean_amortized_deployment_minutes": {str(workload): mean(
                                  r["deployment_minutes"] for r in cells) + arm_setup / workload
                                  for workload in design.AMORTIZATION}}
            summaries[scope][cap] = table
            contrasts[scope][cap] = {}
            for arm in CONTRASTS:
                a, b = [[passed(results.find(ident, design.CANONICAL, u, index)) for ident in ids]
                        for u in ("aware", arm)]
                row = pair_counts(a, b)
                if scope == "overall" and index == 2 and complete:
                    point, low, high = paired(row["wins"], row["losses"], len(ids))
                    row["simultaneous_95_percent_interval_points"] = [100 * low, 100 * high]
                    row["gain_points"] = 100 * point
                contrasts[scope][cap][arm] = row
            misses = [ident for ident in ids if not passed(results.find(ident, design.CANONICAL, "numerical", index))]
            branches = {a: [replay_index[ident, index, a] for ident in misses] for a in design.REPLAY}
            replayed = {r["target_id"] for records in branches.values() for r in records if r["state"] == "recovered"}
            matched = {ident for ident in misses if any(passed(results.find(ident, design.CANONICAL, arm, index))
                                                       for arm in ("aware", "blind", "learned"))}
            witness_backed = {r["target_id"] for r in study.manifest["witnesses"] if r["accepted"]}
            recovery = len(replayed | matched)
            recoverability[scope][cap] = {"accepted_targets": len(ids),
                "passing_witnesses": sum(i in witness_backed for i in ids), "numerical_misses": len(misses),
                "witness_backed_misses": sum(i in witness_backed for i in misses),
                "witness_backed_miss_fraction": ratio(sum(i in witness_backed for i in misses), len(misses)),
                "recoveries": recovery, "recoveries_per_miss": ratio(recovery, len(misses)),
                "recoveries_per_target": ratio(recovery, len(ids)), "replay_recoveries": len(replayed),
                "matched_recoveries": len(matched), "replay_actions": {action: {
                    "branch_states": count(records, lambda row: row["state"]),
                    "untested": sum(not row["tested"] for row in records),
                    "recovered_per_audited_numerical_miss": ratio(sum(r["state"] == "recovered" for r in records), len(misses))}
                    for action, records in branches.items()}}
    evidence = annotations(results, by_decision, replay_index)
    evidence_table = defaultdict(list)
    for row in evidence:
        evidence_table[row["checkpoint"], row["contrast"], row["winner"]].append(row)
    evidence_counts = {}
    for key, rows in evidence_table.items():
        evidence_counts["/".join(map(str, key))] = {"discordances": len(rows),
            "aware_actions": count(rows, lambda r: r["action_categories"][0]),
            "comparator_actions": count(rows, lambda r: r["action_categories"][1]),
            "residual_patterns": count(rows, lambda r: r["residual_pattern"]),
            "aware_evidence": count(rows, lambda r: r["evidence"]["aware"]["status"], EVIDENCE),
            "comparator_evidence": count(rows, lambda r: r["evidence"][key[1]]["status"], EVIDENCE)}
    anchor_rows = repeatability(target_rows, results, by_decision)
    decisions_summary = {}
    groups = {(d["arm"], d.get("model_id"), d.get("effort")) for d in decision_rows}
    for arm, model, effort in sorted(groups, key=str):
        local = [d for d in decision_rows if (d["arm"], d.get("model_id"), d.get("effort")) ==
                 (arm, model, effort)]
        decisions_summary[arm] = {"model": model, "effort": effort, "issued": len(local),
                                  "failure": count(local, lambda d: d["failure"] or "valid")}
    stages = {stage: totals([e for e in ledger if e["stage"] == stage])
              for stage in sorted({r["stage"] for r in ledger})}
    physical = totals([row for row in ledger if not row.get("virtual_charge")])
    return {"complete": complete, "purpose": "ESTIMATION", "practical_reference_points": 10,
            "yield_and_failures": summaries, "paired": contrasts, "recoverability": recoverability,
            "decision_evidence_summary": evidence_counts, "decision_failures": decisions_summary,
            "repeatability": anchor_rows, "physical_study_cost": physical, "stage_cost": stages,
            "one_time_preparation": setup}, evidence


def repeatability(target_rows, results, decisions):
    anchors = []
    directions = {str(cap): {arm: {"strictly_positive": 0, "strictly_negative": 0} for arm in CONTRASTS}
                  for cap in (1, 2)}
    for row in target_rows:
        if not row["anchor"]:
            continue
        checkpoints = {}
        for cap in (1, 2):
            arms, verified = {}, {}
            for arm in design.MATCHED:
                outcomes = [results.find(row["target_id"], seed, arm, cap) for seed in design.REPEAT_SEEDS]
                verified[arm] = [passed(o) for o in outcomes]
                trajectories = [[d["choice"] for d in decisions[row["target_id"], seed, arm]
                                 if d["decision_index"] <= cap] for seed in design.REPEAT_SEEDS]
                action_sequences = [[choice["action"] if choice else None for choice in path] for path in trajectories]
                nominees = [outcome["geometry_hash"] for outcome in outcomes]
                arms[arm] = {"verified": sum(verified[arm]), "scheduled": len(outcomes),
                             "distinct_action_sequences": len({tuple(path) for path in action_sequences}),
                             "action_sequences": action_sequences, "distinct_handoffs": len(set(nominees) - {None}),
                             "handoffs": nominees}
            pairs = {}
            for arm in CONTRASTS:
                p = pair_counts(verified["aware"], verified[arm])
                p["ties"] = p["both_pass"] + p["both_fail"]
                pairs[arm] = p
                directions[str(cap)][arm]["strictly_positive"] += p["wins"] == 5
                directions[str(cap)][arm]["strictly_negative"] += p["losses"] == 5
            checkpoints[str(cap)] = {"arms": arms, "paired": pairs}
        anchors.append({"target_id": row["target_id"], "task": row["task"], "family": row["family"],
                        "checkpoints": checkpoints})
    return {"anchors": anchors, "consistent_direction_counts": directions}


def mirror(scores):
    if not scores["complete"]:
        return pending("Study incomplete. An interrupted issued request lacks a complete deployment cost.",
                       scores["sealed_episodes"])
    rows = scores["yield_and_failures"]
    paired_rows = scores["paired"]
    recovery = scores["recoverability"]
    direction = scores["repeatability"]["anchors"]
    high = "2"
    evidence = scores["decision_evidence_summary"]
    summary = {}
    for scope in ("overall", *(f"task/{task}" for task in TASKS)):
        r, pairs, recovered = rows[scope][high]["aware"], paired_rows[scope][high], recovery[scope][high]
        tags = None if scope == "overall" else scope.split("/")[1]
        anchors = [a for a in direction if tags is None or a["task"] == tags]
        sources = list(evidence.items()) if tags is None else []
        n = sum(v["discordances"] for name, v in sources if name.startswith("2/blind/"))
        valid = sum(v["aware_evidence"]["PRESENT"] for name, v in sources if name.startswith("2/blind/"))
        summary[scope] = dict(zip(METRICS, (
            r["verified_rate"], pairs["blind"]["gain_points"],
            recovered["recoveries_per_miss"] if recovered["recoveries_per_miss"] is not None else "NA: no numerical misses",
            r["independent_failure_rate"] if r["independent_failure_rate"] is not None else "NA: no checked aware nominations",
            ratio(valid, n) if n else "NA: no aggregated high-cap aware–blind evidence for this scope",
            ratio(sum(a["checkpoints"][high]["arms"]["aware"]["verified"] for a in anchors), 5 * len(anchors)),
            r["median_minutes"])))
    return {"metrics": summary.pop("overall"), "per_dataset": {k.split("/")[1]: v for k, v in summary.items()},
            "notes": "Estimation at the higher cap. Paired gain is aware minus blind in percentage points. "
                     "Cost is median serialized active minutes for aware deployment prefixes. "
                     "The detailed scores report both caps, all arms, coverage, costs and denominators."}


def pending(reason, count_sealed=0):
    return {"metrics": {"Scheduled held-out episodes scored": count_sealed,
                        **{name: "NA: " + reason for name in METRICS}},
            "per_dataset": {}, "notes": reason}


def release(out, results, frozen, study=None, sessions=None):
    from .runner import Sessions, Study

    out, results = Path(out), Path(results)
    marker = out / "released.json"
    if marker.exists():
        record = load(marker)
        if record["lock_hash"] != digest(frozen) or any(sha(out / name) != expected
                                                      for name, expected in record["files"].items()):
            raise ValueError("Released benchmark files differ from their recorded hashes")
        scores = load(out / "scores.json")
        save(results, mirror(scores))
        return scores
    wall, cpu = time.perf_counter(), time.process_time()
    study = study or Study(out, frozen, load(out / "private/manifest.json"))
    sessions = sessions or Sessions(out, frozen, study.keys)
    if len(study.keys) != 516 or len(study.targets) != 60:
        raise ValueError("Mandatory held-out schedule is incomplete")
    ledger, started, chosen, handoffs, replay_records = list(study.manifest["ledger"]), [], [], [], []
    for path in sorted((out / "private/shared_starts").glob("*/000001.json")):
        ledger.append(load(path)["event"])
    issued = {}
    def collect(episode, replay=False):
        events = {event["event_id"]: event for event in episode["ledger"]}
        verify_checkpoint(episode["handoffs"], events)
        hashes = {r["checkpoint"]: r["geometry_hash"] for r in episode["handoffs"]}
        for decision in episode["decisions"]:
            index = decision["decision_index"]
            event = events[decision["decision_event"]]
            if (decision["packet_hash"] != digest(decision["visible_packet"]) or
                hashes[index] != decision["resolved_nomination_hash"] or
                decision["public_checkpoint_cap"] != episode["handoffs"][index - 1]["cap"]):
                raise ValueError("Episode decision does not reconcile with its sealed checkpoint")
            req_id = decision["request_id"]
            if req_id:
                if req_id in issued or req_id not in sessions.entries:
                    raise ValueError("Unmatched issued checkpoint decision")
                stamp = sessions.entries[req_id]
                if digest(json.loads(stamp["request"]["input"][0]["content"])) != decision["packet_hash"]:
                    raise ValueError("Issued packet differs from scored decision")
                if event["model_calls"] != 1:
                    raise ValueError("Model request is absent from checkpoint cost")
                issued[req_id] = event
            decision["affected_checkpoints"] = [h["checkpoint"] for h in episode["handoffs"]
                                                if decision["decision_event"] in h["event_ids"]]
        started.append(episode["start"])
        chosen.extend(episode["decisions"])
        ledger.extend(episode["ledger"])
        if not replay:
            handoffs.extend(episode["handoffs"])

    for key in study.keys:
        episode = load(study.folder(key) / "sealed.json")
        collect(episode)
        if key[1] != design.CANONICAL or key[2] != "numerical":
            continue
        choice = episode["decisions"][0]["choice"] if episode["decisions"] else None
        tested = {}
        for action in design.REPLAY:
            required = (any(not passed(r) for r in episode["handoffs"]) and
                        not (choice and choice["action"] == action))
            if required:
                branch_key = (key[0], key[1], "forced_" + action)
                branch = load(study.folder(branch_key) / "sealed.json")
                if branch["scope"]["bundle_hash"] != episode["scope"]["bundle_hash"]:
                    raise ValueError("Replay changed the matched start")
                collect(branch, replay=True)
                tested[action] = branch["handoffs"]
            for index, base in enumerate(episode["handoffs"]):
                branch = tested[action][index] if required else None
                state = ("not_needed_numerical_pass" if passed(base) else
                         "untested_matches_baseline_action" if not required else
                         "recovered" if passed(branch) else "tested_without_recovery")
                replay_records.append({"target_id": key[0], "task": base["task"], "family": base["family"],
                       "checkpoint": base["checkpoint"], "first_action": action, "state": state,
                       "baseline_status": base["status"], "tested": required, "handoff": branch})
    if set(issued) != set(sessions.entries) or len(issued) > design.MAX_CALLS:
        raise ValueError("Issued requests and charged policy decisions differ")
    if len({row["event_id"] for row in ledger}) != len(ledger):
        raise ValueError("Duplicate global ledger ID")
    complete = not any(row["cost_incomplete"] for row in issued.values())
    scores, evidence = summarize(study, handoffs, chosen, replay_records, ledger, complete)
    scores.update(sealed_episodes=len(study.keys), issued_subscription_calls=len(issued),
                  incomplete_cost_requests=sum(row["cost_incomplete"] for row in issued.values()),
                  calendar_wait=load(out / "calendar_wait.json") if (out / "calendar_wait.json").exists() else [],
                  release_preparation_wall_minutes=(time.perf_counter() - wall) / 60,
                  release_preparation_cpu_seconds=time.process_time() - cpu)
    inventory = sessions.inventory()
    files = {"targets.jsonl": study.manifest["targets"], "starts.jsonl": started, "handoffs.jsonl": handoffs,
             "decisions.jsonl": chosen, "witnesses.jsonl": study.manifest["witnesses"], "ledger.jsonl": ledger,
             "replay.jsonl": replay_records, "discordance.jsonl": evidence, "issuance.jsonl": inventory}
    for name, rows in files.items():
        save(out / name, rows, rows=True)
    manifest = {k: v for k, v in study.manifest.items() if k not in ("ledger", "witnesses")}
    manifest.update(salt=load(out / "private/salt.json")["salt"], lock_hash=digest(frozen),
                    complete=complete, sources=frozen["source_sha256"], schedule=study.keys,
                    transport=frozen["transport"], analysis=frozen["analysis"])
    save(out / "manifest.json", manifest)
    save(out / "scores.json", scores)
    (out / "availability.md").write_text(
        "# Data and code availability\n\n"
        "The held-out release includes accepted and rejected witness draws, derived streams, the evaluator salt, "
        "design briefs, starting candidates, decisions, independent checks, cost events and scoring outputs. "
        "Raw tool-free subscription events and their issued packets are under `private/requests`. "
        "The pilot inputs, controller, geometry rules and physical solvers are provided in the baseline repository. "
        "The registered analysis can be reproduced from recorded events without inference. "
        "Fresh model calls require the authorized subscription host and an available pinned model.\n",
        encoding="utf-8")
    save(marker, {"lock_hash": digest(frozen), "files": {name: sha(out / name) for name in
         (*files, "manifest.json", "scores.json", "availability.md")}})
    save(results, mirror(scores))
    state = study.status(sessions, "complete" if complete else "incomplete")
    save(out / "progress.json", {**state, "scorer_outputs_released": True})
    return scores
