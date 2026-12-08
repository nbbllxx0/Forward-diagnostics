"""Fit the registered recipe once and rank the pilot's public seed bank."""
import hashlib
import json
import tempfile
import time
import tomllib
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

from .controller import coordinates
from .geometry import TASKS, family
from .harness import Ledger, append, digest, trajectory
from .packet import maximum, residual
from .physics import Physics
from .plan_transport import check_record, load, rows, write
from .targets import draws

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "runs/dev-v2"
SEED = 41003


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_head(task, head, geometries):
    x = np.stack([coordinates(task, g) for g in geometries])
    powers = np.array(head["powers"])
    features = np.prod(x[:, None, :] ** powers[None, :, :], axis=2)
    z = (features - head["mean"]) / head["scale"]
    return z @ np.array(head["coef"]).T + head["intercept"]


def fit(task, labels, recipe):
    x = np.stack([coordinates(task, row["geometry"]) for row in labels])
    y = np.stack([row["response"] for row in labels])
    poly = PolynomialFeatures(recipe["degree"], include_bias=False)
    features = poly.fit_transform(x)
    scaler = StandardScaler(with_mean=recipe["standardize"], with_std=recipe["standardize"])
    z = scaler.fit_transform(features)
    ridge = Ridge(alpha=recipe["ridge_penalty"], fit_intercept=recipe["fit_intercept"], solver="svd")
    ridge.fit(z, y)
    head = {"powers": poly.powers_.tolist(),
            "mean": scaler.mean_.tolist() if recipe["standardize"] else 0,
            "scale": scaler.scale_.tolist() if recipe["standardize"] else 1,
            "coef": np.atleast_2d(ridge.coef_).tolist(),
            "intercept": np.atleast_1d(ridge.intercept_).tolist()}
    predicted = evaluate_head(task, head, [r["geometry"] for r in labels])
    np.testing.assert_allclose(predicted, ridge.predict(z).reshape(y.shape), atol=1e-11)
    return head


def train(dest, physics, ledger, recipe, receipt, original):
    heads = {}
    source = PILOT / "seed_labels.jsonl"
    for task, stream in zip(TASKS, np.random.SeedSequence(SEED).spawn(len(TASKS))):
        labels = [{"geometry": r["geometry"], "response": r["forward"]["response"],
                   "event_id": r["event_id"], "source": "pilot"}
                  for r in original if r["task"] == task and r["forward"].get("converged")
                  and r["forward"].get("operable", True) and r["forward"].get("response") is not None]
        seen = {tuple(r["geometry"]) for r in labels}
        for geom, eligible in draws(task, np.random.default_rng(stream), "development"):
            if len(labels) >= 48:
                break
            if not eligible or tuple(geom) in seen:
                continue
            seen.add(tuple(geom))
            response, event = ledger.measure("training_labels", "forward", lambda: physics.forward(task, geom),
                                             {"task": task, "geometry_hash": digest(geom)})
            if response.get("converged") and response.get("operable", True) and response.get("response") is not None:
                labels.append({"geometry": geom, "response": response["response"], "event_id": event["event_id"],
                               "source": "surrogate_ledger"})
        if len(labels) != 48 or any(family(task, r["geometry"]) != "development" for r in labels):
            raise ValueError("Unexpected training bank")
        for label in labels:
            append(dest / "training.jsonl", {"task": task, **label})
        heads[task], _ = ledger.measure("training", "fit", lambda: fit(task, labels, recipe), {"task": task})
    write(dest / "frozen.json", {"version": 1, "recipe": recipe, "training_seed": SEED, "heads": heads,
          "receipt_sha256": sha(receipt), "shared_pilot_labels_sha256": sha(source),
          "training_sha256": sha(dest / "training.jsonl"), "source_sha256": sha(Path(__file__)),
          "numpy": np.__version__, "sklearn": sklearn.__version__})


def screen(dest, settings, physics, ledger, original, seed_events):
    frozen = load(dest / "frozen.json")
    budgets = load(PILOT / "budget.json")["tasks"]
    targets = lines(PILOT / "targets.jsonl")
    starts = {row["target_id"]: row["bundle"] for row in lines(PILOT / "starts.jsonl")}
    for row in targets:
        task, ident, target = row["task"], row["target_id"], np.array(row["target"])
        if row["family"] != "development":
            raise ValueError("Unexpected screening target")
        bank = [r["geometry"] for r in original if r["task"] == task and r["forward"].get("converged")
                and r["forward"].get("operable", True) and r["forward"].get("response") is not None]
        def rank():
            preds = evaluate_head(task, frozen["heads"][task], bank)
            idx = int(np.argmin([maximum(task, residual(task, pred, target)) for pred in preds]))
            # Return the nominated bank geometry and the same public alternate inverse-fit geometry.
            inverse, = [g for name, g in starts[ident] if name == "inverse_fit"]
            return [("surrogate_rank", bank[idx]), ("inverse_fit", inverse)]
        scope = {"task": task, "target_id": ident, "arm": "frozen_forward_surrogate"}
        seeds, timing = ledger.measure("deployment", "rank", rank, scope)
        # The shared pilot prepared both starts; include the full original preparation cost.
        budget = budgets[task]
        ref = budget["workloads"][0]["component_minutes"]
        source_event = seed_events[ident]
        common = ledger.record("deployment", "shared_seed_preparation", source_event["active_minutes"] * 60,
                               source_event["host_cpu_seconds"], {**scope, "pilot_event": source_event["event_id"]})
        decisions, handoffs = trajectory(task, target, seeds, budget["caps"], settings["controller"], None,
            lambda g: physics.forward(task, g), lambda g: physics.verify(task, g, target),
            ledger, scope, reserves={"checker": ref["checker"], "forward": ref["initial_forward"]},
            seed_events=(common["event_id"], timing["event_id"]))
        for name, entries in (("decisions", decisions), ("handoffs", handoffs)):
            for entry in entries:
                append(dest / (name + ".jsonl"), entry)


def main():
    dest = PILOT / "surrogate"
    if dest.exists():
        data = load(dest / "frozen.json")
        if sha(dest / "training.jsonl") != data["training_sha256"]:
            raise ValueError("Frozen training data changed")
        return
    with (ROOT / "study.toml").open("rb") as f:
        settings = tomllib.load(f)
    bundle = PILOT / "host"
    row, = [r for r in rows(bundle) if r["label"] == "recipe"]
    receipt = bundle / "plan_sessions" / (row["request_id"] + ".json")
    record, recipe, _ = check_record(bundle, row)
    original = lines(PILOT / "seed_labels.jsonl")
    pilot_ledger = lines(PILOT / "ledger.jsonl")
    seed_events = {e["target_id"]: e for e in pilot_ledger if e["stage"] == "seed_preparation"}
    with tempfile.TemporaryDirectory(dir=PILOT) as temp, threadpool_limits(limits=1):
        stage = Path(temp) / "surrogate"
        stage.mkdir()
        physics, ledger = Physics(settings, stage), Ledger(stage)
        start = time.perf_counter()
        train(stage, physics, ledger, recipe, receipt, original)
        screen(stage, settings, physics, ledger, original, seed_events)
        shared_ids = {r["event_id"] for r in lines(stage / "training.jsonl") if r["source"] == "pilot"}
        write(stage / "costs.json", {"wall_seconds": time.perf_counter() - start,
              "additional_model_calls": 0, "recipe_seconds": record["elapsed_seconds"],
              "shared_label_seconds": 60*sum(e["active_minutes"] for e in pilot_ledger if e["event_id"] in shared_ids),
              "additional_label_seconds": 60*sum(e["active_minutes"] for e in ledger.events if e["stage"] == "training_labels"),
              "fit_seconds": 60*sum(e["active_minutes"] for e in ledger.events if e["stage"] == "training"),
              "author_hours": None})
        stage.rename(dest)


if __name__ == "__main__":
    main()
