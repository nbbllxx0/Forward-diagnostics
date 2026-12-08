"""Reconcile development receipts, capped checkpoints and fixed-path latency sensitivity."""
import argparse
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import median

from .harness import digest
from .pilot import write_json
from .plan_transport import check_record, load, rows
from .results import read_rows


def audit(run):
    gate = load(run / "gate.json")
    budget = load(run / "budget.json")
    ledger_rows = read_rows(run / "ledger.jsonl")
    ledger = {row["event_id"]: row for row in ledger_rows}
    assert len(ledger) == len(ledger_rows)
    assert gate["model"]["isolation_pass"]

    bundle = run / "host"
    calibrations = {}
    response_ids = set()
    for registration in rows(bundle):
        receipt, _, usage = check_record(bundle, registration)
        label = registration["label"]
        sample = gate["model"]["samples"][label]
        event = ledger[sample["event"]["event_id"]]
        response_id = receipt["response"]["id"]
        assert response_id not in response_ids
        response_ids.add(response_id)
        assert sample["admitted"] and event["model_calls"] == 1
        assert event["request_id"] == receipt["request_id"]
        assert event["model_id"] == receipt["response"]["model"]
        assert event["effort"] == registration["effort"]
        assert all(event[name] == count for name, count in usage.items())
        assert isclose(event["active_minutes"] * 60, receipt["elapsed_seconds"])
        calibrations[label] = {name: event[name] for name in (
            "event_id", "request_id", "model_id", "effort", "scalar_minutes", "fees_usd", *usage)}

    for task_budget in budget["tasks"].values():
        for work in task_budget["workloads"]:
            assert work["model_event_ids"] == [calibrations["aware"]["event_id"]] * work["checkpoint"]
            work_minutes = sum(ledger[key]["scalar_minutes"] for key in
                               work["mechanics_event_ids"] + work["model_event_ids"])
            assert isclose(work["cap"], budget["multiplier"] * work_minutes)

    starts = {row["target_id"]: row for row in read_rows(run / "starts.jsonl")}
    handoffs = read_rows(run / "handoffs.jsonl")
    replays = read_rows(run / "replay.jsonl")
    decisions = {(row["target_id"], row["arm"], row["decision_index"]): row
                 for row in read_rows(run / "decisions.jsonl")}
    baseline = {(row["target_id"], row["checkpoint"]): row for row in handoffs}
    by_checkpoint = {(row["target_id"], row["arm"], row["checkpoint"]): row for row in handoffs + replays}
    recovery_paths = []
    for row in handoffs + replays:
        target_id, arm, checkpoint = row["target_id"], row["arm"], row["checkpoint"]
        prefix = row["prefix_event_ids"]
        ids = row["event_ids"]
        assert len(ids) == len(set(ids))
        assert ids[:len(prefix)] == prefix and starts[target_id]["event_id"] in prefix
        assert all(ledger[key]["kind"] != "checker" for key in prefix)
        tail = ids[len(prefix):]
        assert len(tail) == (row["checker"] is not None) and all(ledger[key]["kind"] == "checker" for key in tail)
        if checkpoint == 2:
            lower = by_checkpoint[target_id, arm, 1]["prefix_event_ids"]
            assert prefix[:len(lower)] == lower
        assert row["geometry_hash"] == (digest(row["geometry"]) if row["geometry"] is not None else None)
        cost = sum(ledger[key]["scalar_minutes"] for key in ids)
        cap = budget["tasks"][row["task"]]["caps"][checkpoint - 1]
        assert isclose(row["deployment_minutes"], cost) and row["cap"] == cap
        issued = [decisions[target_id, arm, index] for index in range(1, checkpoint + 1)
                  if (target_id, arm, index) in decisions]
        assert all(decision["decision_event"] in prefix for decision in issued)
        if row["status"] == "verified_pass":
            assert cost <= cap and row["checker"]["status"] == "verified_pass"
        if "first_action" not in row:
            continue
        assert decisions[target_id, arm, 1]["packet_hash"] == decisions[target_id, "numerical", 1]["packet_hash"]
        original = baseline[target_id, checkpoint]
        recovered = original["status"] != "verified_pass" and row["status"] == "verified_pass"
        assert recovered == row["same_cap_recovered"]
        if recovered:
            scenarios = {}
            for label in ("aware", "blind"):
                total = cost + len(issued) * calibrations[label]["scalar_minutes"]
                scenarios[label] = {"charged_minutes": total, "within_cap": total <= cap}
            recovery_paths.append({"target_id": target_id, "task": row["task"], "checkpoint": checkpoint,
                                   "actions": [decision["choice"]["action"] for decision in issued],
                                   "geometry_hash": row["geometry_hash"], "checker": row["checker"],
                                   "cap": cap, "numerical_path_minutes": cost, "issued_decisions": len(issued),
                                   "latency_sensitivity": scenarios})

    summaries = {}
    for task in (None, *budget["tasks"]):
        group = handoffs if task is None else [row for row in handoffs if row["task"] == task]
        summaries[task or "overall"] = {}
        for checkpoint in (1, 2):
            selected = [row for row in group if row["checkpoint"] == checkpoint]
            paths = [row for row in recovery_paths if row["checkpoint"] == checkpoint
                     and (task is None or row["task"] == task)]
            costs = sorted(row["deployment_minutes"] for row in selected)
            summaries[task or "overall"][str(checkpoint)] = {
                "outcomes": dict(Counter(row["status"] for row in selected)),
                "scheduled": len(selected), "checked": sum(row["checker"] is not None for row in selected),
                "median_deployment_minutes": median(costs),
                "same_cap_recovered_targets": len({row["target_id"] for row in paths}),
                "targets_with_path_within_cap_after_latency_charge": {
                    label: len({row["target_id"] for row in paths if row["latency_sensitivity"][label]["within_cap"]})
                    for label in ("aware", "blind")},
            }

    return {
        "interpretation": "Fixed-path sensitivity adds one observed calibration latency per issued replay decision. "
                          "It neither runs a live policy nor re-executes private cutoffs or actions. The registered "
                          "zero-model replay outcome uses the measured numerical prefix.",
        "calibrations": calibrations,
        "summaries": summaries,
        "recovering_paths": recovery_paths,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.run / "calibrated_replay_audit.json", audit(args.run))


if __name__ == "__main__":
    main()
