"""Entry points for the registered development screen and access gate."""
import argparse
import json
import shutil
import sys
import tomllib
from pathlib import Path

from threadpoolctl import threadpool_limits

from .pilot import METRICS, development, write_json


def full(lock_path, seed, out, results):
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    total = 4 * int(lock.get("accepted_target_count", 60)) + 96
    gate_path = lock_path.parent / "gate.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
    denial_path = Path("llm_call_request.0.deny.json")
    denied = json.loads(denial_path.read_text()) if denial_path.exists() else {}
    blockers = []
    if not lock:
        blockers.append("Author-approved pilot lock is absent.")
    if gate.get("status") == "paused":
        blockers.append("The development gate is paused.")
    if lock.get("call_batch_approved") is not True:
        if denied.get("estimated_calls") == total:
            blockers.append(f"The earlier up-to-{total}-call experiment batch was declined.")
        else:
            blockers.append(f"The up-to-{total}-call experiment batch requires supervisor approval.")
            if lock.get("funded_scope_approved") is True and gate.get("status") != "paused":
                write_json(Path("llm_call_request.json"), {
                    "purpose": "Mandatory confirmation comparison and fixed-anchor repeat blocks",
                    "estimated_calls": total,
                    "plan": "Run the approved four-arm comparison and anchor repeats with two decision "
                            "opportunities per episode. Include the zero-live-call references, witnesses and replays.",
                })
    if lock.get("funded_scope_approved") is not True:
        blockers.append("Study scale, resources and analysis purpose require author approval.")
    if blockers:
        note = " ".join(blockers) + " Held-out targets remained sealed."
        write_json(results, {"metrics": {"Scheduled confirmation episodes scored": 0,
                                        **{name: "NA: confirmation not run" for name in METRICS}},
                             "per_dataset": {}, "notes": note})
        print(note)
        return 3
    raise SystemExit("The development screen has not released fitted policies for confirmation.")


def main():
    p = argparse.ArgumentParser()
    parser = p.add_subparsers(dest="mode", required=True)
    dev = parser.add_parser("dev")
    dev.add_argument("--settings", type=Path, required=True)
    dev.add_argument("--prepare-scored", action="store_true", help="freeze the local five-target development schedule")
    run = parser.add_parser("full")
    run.add_argument("--lock", type=Path, required=True)
    for command in (dev, run):
        command.add_argument("--seed", type=int, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--results", type=Path)
    args = p.parse_args()
    if args.mode == "full":
        return full(args.lock, args.seed, args.out, args.results or Path("results/full.json"))
    if args.prepare_scored:
        from .scored_development import PILOT, ROOT, register

        if args.seed != 41001 or args.out.resolve() != PILOT or args.settings.resolve() != ROOT / "study.toml":
            p.error("scored development preparation requires the registered development directory, settings and seed")
        register()
        print("Five-target development schedule, selector and fixtures frozen for the host.")
        return 0
    if (args.out / "five_target/plan.json").is_file():
        # A rerun measures new wall times. Keep the registered comparison's input events immutable.
        from .plan_transport import rows

        source = args.out / "host"
        args.out = args.out / "reproduction"
        destination = args.out / "host"
        (destination / "plan_sessions").mkdir(parents=True, exist_ok=True)
        inputs = ["requests.json", "local_preflight.json"]
        for row in rows(source):
            inputs.extend(spec["name"] for spec in row["files"].values())
            inputs.extend(f"plan_sessions/{row['request_id']}.{suffix}" for suffix in ("issued", "json"))
        for name in inputs:
            shutil.copy2(source / name, destination / name)
    with args.settings.open("rb") as settings_file, threadpool_limits(limits=1):
        gate = development(tomllib.load(settings_file), args.seed, args.out,
                           args.results or Path("results/subset.json"))
    print(" ".join(gate["reason"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
