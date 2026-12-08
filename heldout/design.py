"""Pre-draw freeze, evaluator-only target construction and fixed start rules."""
from hashlib import sha256
import platform
from pathlib import Path
import secrets
import tomllib

import numpy as np
import scipy
import sklearn
import threadpoolctl

from inverse_repair import scored_transport as transport
from inverse_repair.frozen_surrogate import evaluate_head, lines, sha
from inverse_repair.geometry import BOUNDS, TASKS, family, geometry_ok
from inverse_repair.harness import digest
from inverse_repair.linkage import cycle
from inverse_repair.packet import maximum, residual
from inverse_repair.physics import Physics
from inverse_repair.scored_development import preflight as development_preflight
from inverse_repair.targets import Label, starts

from .io import Journal, issue, load, save

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "runs/dev-v2"
LOCK = PILOT / "lock.json"
OUT = ROOT / "runs/full"
RESULTS = ROOT / "results/full.json"
ROOT_SEED = 41002
REPEAT_SEEDS = tuple(range(43101, 43106))
CANONICAL = REPEAT_SEEDS[0]
FAMILIES = {"airfoil": ("positive", "negative"), "cell": ("positive", "negative"), "linkage": ("low", "high")}
FAMILY_NAMES = {"airfoil": ("forward-biased camber", "aft-biased camber"),
                "cell": ("axial-dominant strips", "diagonal-dominant strips"),
                "linkage": ("short crank", "long crank")}
MATCHED = ("numerical", "learned", "aware", "blind")
DEPLOYMENT = ("cold_start_classical", "frozen_learned_inverse", "frozen_forward_surrogate")
REPLAY = ("restart", "repair_small")
MAX_CALLS = 336
PER_FAMILY = 10
AMORTIZATION = (60, 528, 780, 816, 1110)
APPROVAL = {
    "authority": "Direct author approval in task guidance",
    "supersedes": ["prior 336-call denial", "prior held-out seal on execution",
                   "exploratory closeout restriction", "development ceiling as a launch veto"],
    "purpose": "ESTIMATION",
    "practical_margin": 0.10,
    "blocks": ["A", "B", "C", "D"],
    "targets": 60,
    "maximum_additional_subscription_calls": MAX_CALLS,
    "optional_E": False,
    "balanced_extensions": 0,
    "host_owns_live_dispatch": True,
}


def inputs():
    plan = development_preflight()
    config = tomllib.loads((ROOT / "study.toml").read_text(encoding="utf-8"))
    if config["models"]["repair"] != transport.MODEL or config["models"]["repair_effort"] != transport.EFFORT:
        raise ValueError("Frozen model configuration differs from transport")
    budget = load(PILOT / "budget.json")["tasks"]
    caps = {task: [work["cap"] for work in budget[task]["workloads"]] for task in TASKS}
    if any(len(values) != 2 or not (0 < values[0] < values[1]) for values in caps.values()):
        raise ValueError("Invalid frozen staged caps")
    return plan, config, budget, caps


def registration(lock_path):
    plan, config, budget, caps = inputs()
    immutable = [*sorted((ROOT / "heldout").glob("*.py")), *sorted((ROOT / "inverse_repair").glob("*.py")),
                 ROOT / "study.toml", ROOT / "requirements.txt", ROOT / "experiment.json",
                 ROOT / "llm_call_request.0.deny.json",
                 *(PILOT / p for p in ("gate.json", "engineering_schema.json", "airfoil_references.json",
                                      "checkpoint_and_packet_fixtures.json", "precision.json", "timing.json",
                                      "five_target/plan.json", "five_target/fixtures.json",
                                      "five_target/selector.json", "five_target/scores.json",
                                      "five_target/ledger.jsonl", "five_target/decisions.jsonl",
                                      "five_target/handoffs.jsonl", "five_target/preparation.json"))]
    return {"version": "heldout-estimation/1", "approval": APPROVAL,
            "call_batch_approved": True, "funded_scope_approved": True, "accepted_target_count": 60,
            "root_seed": ROOT_SEED, "repeat_seeds": list(REPEAT_SEEDS), "per_family": PER_FAMILY,
            "families": {task: dict(zip(FAMILIES[task], FAMILY_NAMES[task])) for task in TASKS},
            "matched": list(MATCHED), "deployment": list(DEPLOYMENT), "replay": list(REPLAY),
            "replay_rule": "Any canonical numerical miss at either cap; skip branches matching the first chosen action.",
            "caps_minutes": caps, "calibration_components": budget,
            "decision_reserve_minutes": plan["decision_reserve_minutes"],
            "controller": config["controller"], "settings": config,
            "development_inputs": plan["source_sha256"],
            "target_stream": "SHA256(root, salt, task, family) then NumPy PCG64 uniform legal-box draws",
            "witness_rule": "Fixed family and geometry filters, converged independent response, then verified against its fine response.",
            "target_order": "registered task/family order, next accepted draw; 5 of each primary per family",
            "agent_order": "independent evaluator stream from the registered root and repeat seed",
            "anchor_rule": "first accepted draw in each task-family stratum",
            "cost": "serialized active minutes, charge only each checkpoint's own independent check; zero marginal fees",
            "analysis": {"purpose": "ESTIMATION", "primary_checkpoint": 2, "margin": 0.10,
                         "tail_probability": 0.05/12, "interval": "registered Bernoulli KL inversion",
                         "equal_task_weight": True, "amortization_target_counts": list(AMORTIZATION)},
            "transport": {"version": transport.VERSION, "model": transport.MODEL, "effort": transport.EFFORT,
                          "timeout_seconds": plan["timeout_seconds"], "subscription": True,
                          "tools": [], "store": False, "context": "fresh stateless request",
                          "instructions_hash": plan["instructions_hash"], "schema_hash": plan["schema_hash"],
                          "provider_seed_exposed": False},
            "runtime_versions": {"python": platform.python_version(), "numpy": np.__version__,
                                 "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                                 "threadpoolctl": threadpoolctl.__version__},
            "source_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in immutable}}


def freeze(lock_path, seed):
    if seed != ROOT_SEED:
        raise ValueError("Only the author-approved root seed is registered")
    frozen = registration(lock_path)
    if lock_path.exists():
        if load(lock_path) != frozen:
            raise ValueError("Held-out source, settings or development inputs differ from the lock")
    else:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        issue(lock_path, frozen)
    return frozen


def stream(*parts):
    seed = int(digest([ROOT_SEED, *parts])[:32], 16)
    return seed, np.random.default_rng(seed)


def public_bank():
    bank = {task: [] for task in TASKS}
    for row in lines(PILOT / "seed_labels.jsonl"):
        task, geom, value = row["task"], row["geometry"], row["forward"]
        if value.get("converged") and value.get("operable", True) and value.get("response") is not None:
            if family(task, geom) != "development":
                raise ValueError("A public seed bank entry is outside its development split")
            bank[task].append(Label(tuple(geom), tuple(value["response"])))
    if any(len(items) != 8 for items in bank.values()):
        raise ValueError("Unexpected frozen public catalogue size")
    return bank


def cold_bundle(task, target_id):
    _, generator = stream("cold", task, target_id)
    result = []
    while len(result) < 2:
        geometry = generator.uniform(*BOUNDS[task]).tolist()
        if geometry_ok(task, geometry) and (task != "linkage" or cycle(*geometry[:3])["status"] == "solved"):
            result.append(["target_independent", geometry])
    return result


def target_draws(out, lock, pause):
    sealed = out / "private"
    sealed.mkdir(exist_ok=True)
    salt_path = sealed / "salt.json"
    manifest_path = sealed / "manifest.json"
    commitment_path = out / "witness_commitment.json"
    lock_hash = digest(lock)
    if not salt_path.exists():
        if commitment_path.exists() or manifest_path.exists():
            raise ValueError("Committed evaluator salt is missing")
        issue(salt_path, {"salt": secrets.token_hex(32)})
    salt = load(salt_path)["salt"]
    commitment = {"salt_sha256": sha256(bytes.fromhex(salt)).hexdigest(), "lock_hash": lock_hash}
    if commitment_path.exists():
        if load(commitment_path) != commitment:
            raise ValueError("Witness commitment differs")
    else:
        issue(commitment_path, commitment)
    if manifest_path.exists():
        manifest = load(manifest_path)
        if manifest["commitment"] != commitment:
            raise ValueError("Sealed manifest commitment mismatch")
        return manifest
    physics = Physics(lock["settings"], sealed)
    journal = Journal(sealed / "witness_work", "witness")
    witnesses, targets, streams = [], [], []
    for task in TASKS:
        for family_id in FAMILIES[task]:
            seed, rng = stream("witness", salt, task, family_id)
            order_seed, orders = stream("primary", task, family_id)
            order = orders.permutation(["catalogue"] * 5 + ["inverse_fit"] * 5).tolist()
            streams.append({"task": task, "family": family_id, "witness_seed": seed, "primary_order_seed": order_seed})
            accepted = 0
            draw = 0
            while accepted < PER_FAMILY:
                pause()
                draw += 1
                geometry = rng.uniform(*BOUNDS[task]).tolist()
                record = {"task": task, "family": family_id, "draw_index": draw, "geometry": geometry,
                          "geometry_hash": digest(geometry), "accepted": False, "event_ids": []}
                scope = {"task": task, "family": family_id, "draw_index": draw,
                         "geometry_hash": record["geometry_hash"]}
                if family(task, geometry) != family_id:
                    record["reason"] = "outside_registered_family"
                elif not geometry_ok(task, geometry):
                    record["reason"] = "invalid_geometry"
                else:
                    candidate, event = journal.measure("witness_generation", "witness_independent",
                        lambda: physics.independent(task, geometry), scope)
                    record["event_ids"].append(event["event_id"])
                    record["independent"] = candidate
                    if candidate["status"] != "solved":
                        record["reason"] = candidate.get("reason") or candidate["status"]
                    else:
                        brief = candidate["response"]
                        checked, event = journal.measure("witness_generation", "witness_check",
                            lambda: physics.verify(task, geometry, brief), scope)
                        record["event_ids"].append(event["event_id"])
                        record["checker"] = checked
                        record["reason"] = checked["status"]
                        if checked["status"] == "verified_pass":
                            ident = f"target-{len(targets) + 1:03d}"
                            record.update(accepted=True, target_id=ident)
                            targets.append({"task": task, "family": family_id, "target_id": ident,
                                            "target": brief, "draw_index": draw, "anchor": accepted == 0,
                                            "seed_source": order[accepted]})
                            accepted += 1
                witnesses.append(record)
    journal.verify_consumed()
    manifest = {"commitment": commitment, "streams": streams, "targets": targets,
                "witnesses": witnesses, "ledger": journal.events}
    save(manifest_path, manifest)
    return manifest


def prepare_bundle(row, arm, bank, heads):
    task, target = row["task"], np.array(row["target"])
    if arm == "cold_start_classical":
        return cold_bundle(task, row["target_id"])
    first = "inverse_fit" if arm in DEPLOYMENT else row["seed_source"]
    bundle = starts(task, target, bank[task], first)
    if arm == "frozen_forward_surrogate":
        geometries = [label.geometry for label in bank[task]]
        predictions = evaluate_head(task, heads[task], geometries)
        rank = min(range(len(geometries)), key=lambda index: maximum(task, residual(task, predictions[index], target)))
        bundle = [("surrogate_rank", geometries[rank]), bundle[0]]
    return [[label, list(geometry)] for label, geometry in bundle]


def schedule(manifest):
    rows = []
    for target in manifest["targets"]:
        for seed in (REPEAT_SEEDS if target["anchor"] else (CANONICAL,)):
            _, rng = stream("policy_order", target["target_id"], seed)
            agents = tuple(rng.permutation(("aware", "blind")).tolist())
            for arm in ("numerical", "learned", *agents, *(DEPLOYMENT if seed == CANONICAL else ())):
                rows.append((target["target_id"], seed, arm))
    return rows


def episode_id(key):
    return ".".join(map(str, key))


