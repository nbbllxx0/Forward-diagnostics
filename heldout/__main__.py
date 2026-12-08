"""Offline commands. The host imports heldout.runner.run for live execution."""
import argparse
import json
from pathlib import Path

from . import design
from .io import owner, save
from .runner import preflight, prepare
from .score import pending, release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "preflight", "full"))
    parser.add_argument("--lock", default=design.LOCK, type=Path)
    parser.add_argument("--out", default=design.OUT, type=Path)
    parser.add_argument("--seed", default=design.ROOT_SEED, type=int)
    parser.add_argument("--results", default=design.RESULTS, type=Path)
    parser.add_argument("--draw", action="store_true")
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    if (args.draw or args.controls) and args.command != "prepare":
        parser.error("--draw and --controls are only available to prepare")
    if args.controls and not args.draw:
        parser.error("--controls requires --draw")
    if args.command == "preflight":
        lock = preflight(args.lock, args.out, args.seed)
        print("Prepared for the subscription host using " + lock["transport"]["model"])
        return 0
    if args.command == "prepare":
        outcome = prepare(args.lock, args.out, args.seed, draw=args.draw, controls=args.controls)
    else:
        if (args.out / "released.json").exists():
            lock = preflight(args.lock, args.out, args.seed)
            with owner(args.out):
                scores = release(args.out, args.results, lock)
            outcome = {"status": "complete" if scores["complete"] else "incomplete",
                       "sealed_episodes": scores["sealed_episodes"]}
        else:
            outcome = prepare(args.lock, args.out, args.seed)
            with owner(args.out):
                if (args.out / "released.json").exists():
                    scores = release(args.out, args.results, preflight(args.lock, args.out, args.seed))
                    outcome = {"status": "complete" if scores["complete"] else "incomplete",
                               "sealed_episodes": scores["sealed_episodes"]}
                else:
                    save(args.results, pending("Awaiting the host-operated registered held-out run.",
                                               outcome.get("episodes_sealed", 0)))
    print(json.dumps(outcome))
    return 0 if outcome["status"] != "incomplete" else 3


if __name__ == "__main__":
    raise SystemExit(main())
