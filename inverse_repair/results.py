"""Export only measures supported by the development records."""
import json
from collections import Counter
from statistics import median

from .geometry import TASKS
from .pilot import METRICS, write_json


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def export(out, results):
    witnesses = read_rows(out / "witnesses.jsonl")
    handoffs = read_rows(out / "handoffs.jsonl")
    replays = read_rows(out / "replay.jsonl")
    decisions = read_rows(out / "decisions.jsonl")
    metric = METRICS[2]
    absent = {METRICS[1]: "NA: no paired matched-arm episodes",
              METRICS[4]: "NA: no paired discordances",
              METRICS[5]: "NA: anchors are held out"}

    def summaries(task=None):
        selected = lambda row: task is None or row["task"] == task
        accepted = [r for r in witnesses if selected(r) and r["accepted"]]
        rows = [r for r in handoffs if selected(r)]
        pairs = [r for r in replays if selected(r)]
        issued = [r for r in decisions if selected(r)]
        checkpoints = {}
        for index in (1, 2):
            records = [r for r in rows if r["checkpoint"] == index]
            misses = {r["target_id"] for r in records if r["status"] != "verified_pass"}
            recovered = {r["target_id"] for r in pairs if r["checkpoint"] == index and r["mechanics_recovered"]}
            checked = [r for r in records if r["checker"] is not None]
            forward_passes = [r for r in checked if r["forward_pass"]]
            totals = dict(Counter(r["status"] for r in records))
            checkpoints[str(index)] = {
                "scheduled": len(records), "checked": len(checked), "outcomes": totals,
                "nominal_forward_passes_checked": len(forward_passes),
                "forward_passes_rejected": sum(r["checker"]["status"] != "verified_pass" for r in forward_passes),
                "independent_check_failures": sum(r["checker"]["status"] != "verified_pass" for r in checked),
                "numerical_misses": len(misses), "mechanics_recoveries": len(recovered),
                "recovery_per_miss": len(recovered) / len(misses) if misses else None,
                "recovery_per_scheduled": len(recovered) / len(records) if records else None,
                "median_active_prefix_minutes": median(r["deployment_minutes"] for r in records) if records else None,
            }
        capped = [r for r in rows if r["cap"] is not None and r["checkpoint"] == 2]
        high = [r for r in rows if r["checkpoint"] == 2 and r["checker"] is not None]
        passing = sum(r["checker"]["status"] == "verified_pass" for r in accepted)
        metrics = {metric: passing / len(accepted) if accepted else "NA: no accepted witness targets",
                   METRICS[0]: (sum(r["status"] == "verified_pass" for r in capped) / len(capped) if capped
                                else "NA: registered end-to-end caps were not calibrated"),
                   METRICS[3]: (sum(r["checker"]["status"] != "verified_pass" for r in high) / len(high) if high
                                else "NA: no checked high-checkpoint numerical nominations"),
                   METRICS[6]: (median(r["deployment_minutes"] for r in capped) if capped
                                else "NA: registered deployment cost requires subscription timing"),
                   **absent}
        details = {"verified_witnesses": passing, "accepted_witnesses": len(accepted), "checkpoints": checkpoints,
                   "issued_numerical_and_replay_decisions": len(issued),
                   "failed_issued_decisions": sum(r["failure"] is not None for r in issued)}
        return metrics, details

    all_metrics, combined = summaries()
    datasets = {task: summaries(task) for task in TASKS}
    write_json(results, {"metrics": all_metrics, "per_dataset": {key: pair[0] for key, pair in datasets.items()},
                         "notes": "The witness metric is independently passing witnesses per accepted target. "
                                  "The failure metric is independent-check failures per checked high-checkpoint numerical "
                                  "nomination. Without registered caps, checkpoint and replay counts below are mechanics-only. "
                                  "Registered same-cap recoverability is unavailable where the caps are unmeasured. "
                                  + json.dumps({"overall": combined, "by_task": {key: pair[1] for key, pair in datasets.items()}})})
