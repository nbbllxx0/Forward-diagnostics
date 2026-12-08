"""Host entry point and zero-inference preparation for the registered floor."""
import json
import math
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from inverse_repair import development_selector, scored_transport as transport
from inverse_repair.frozen_surrogate import lines
from inverse_repair.harness import digest, trajectory
from inverse_repair.physics import Physics
from inverse_repair.pilot import forced_policy
from inverse_repair.plan_transport import API

from . import design
from .io import Journal, issue, load, owner, save


LIVE = ("aware", "blind")
USAGE = ("input_tokens", "output_tokens", "cached_input_tokens")


class CouncilPause(Exception):
    pass


def preflight(lock=design.LOCK, out=design.OUT, seed=design.ROOT_SEED):
    lock, out = Path(lock), Path(out)
    if not lock.exists():
        raise ValueError("Run heldout prepare before using the host entry point")
    if not (out / "offline_fixtures.json").exists():
        raise ValueError("The held-out offline fixture record is missing")
    frozen = design.freeze(lock, seed)
    fixtures = load(out / "offline_fixtures.json")
    if fixtures["lock_hash"] != digest(frozen) or fixtures["passed"] is not True:
        raise ValueError("Offline fixtures do not match the frozen study")
    return frozen


def council(out):
    def pause():
        marker, hold = out / "council.pause", out / "calendar_wait_open.json"
        if marker.exists():
            if not hold.exists():
                save(hold, {"start_epoch_seconds": time.time()})
            raise CouncilPause
        if hold.exists():
            waiting = load(hold)
            records = out / "calendar_wait.json"
            prior = load(records) if records.exists() else []
            if not any(item["start_epoch_seconds"] == waiting["start_epoch_seconds"] for item in prior):
                prior.append({**waiting, "minutes": max(0., time.time() - waiting["start_epoch_seconds"]) / 60})
                save(records, prior)
            hold.unlink()
    return pause


class Sessions:
    """Exclusive request issuance and reconciliation across host restarts."""
    def __init__(self, out, frozen, keys, exchange=transport.exchange):
        self.out, self.frozen, self.exchange = out, frozen, exchange
        self.base = out / "private" / "requests"
        self.base.mkdir(parents=True, exist_ok=True)
        self.maximum = frozen["approval"]["maximum_additional_subscription_calls"]
        self.allowed = {design.episode_id(key) for key in keys if key[2] in LIVE}
        self.lock_hash = digest(frozen)
        self.isolation_hash = digest(frozen["transport"])
        prior = [*sorted((design.PILOT / "host/plan_sessions").glob("*.json")),
                 *sorted((design.PILOT / "five_target/episodes").glob("*/d*.receipt.json"))]
        self.seen = {row.get("audit", row.get("response", {})).get("response_id",
                     row.get("response", {}).get("id")) for row in map(load, prior)}
        self.seen.discard(None)
        self.entries = {}
        for marker in sorted(self.base.glob("*/*.issued.json")):
            stamp = load(marker)
            self.validate_stamp(marker, stamp)
            request_id = stamp["request_id"]
            if request_id in self.entries:
                raise ValueError("Duplicate issued request ID")
            self.entries[request_id] = stamp
            receipt = self.receipt_path(marker)
            if receipt.exists():
                self.audit_saved(marker, stamp, load(receipt))
        if len(self.entries) > self.maximum:
            raise ValueError("Issuance ledger exceeds approved call count")

    @staticmethod
    def receipt_path(marker):
        return marker.with_name(marker.name.replace(".issued.json", ".receipt.json"))

    @staticmethod
    def stream_path(marker):
        return marker.with_name(marker.name.split(".")[0])

    def validate_stamp(self, marker, stamp):
        request = stamp["request"]
        index = int(marker.name[1])
        packet = json.loads(request["input"][0]["content"])
        if (marker.parent.name not in self.allowed or marker.name not in ("d1.issued.json", "d2.issued.json")
            or stamp["request_id"] != marker.parent.name + f".d{index}"
            or packet["decision_index"] != index or stamp["lock_hash"] != self.lock_hash
            or stamp["isolation_config_hash"] != self.isolation_hash
            or stamp["request_hash"] != digest(request) or request != transport.request_body(packet)
            or transport.tool_use(request)):
            raise ValueError("Issued marker is outside the registered request surface")

    def audit_saved(self, marker, stamp, receipt):
        if receipt["request_hash"] != stamp["request_hash"] or receipt["request_id"] != stamp["request_id"]:
            raise ValueError("Receipt is detached from the issued request")
        raw_events, partial = transport.read_events(self.stream_path(marker).with_suffix(".events.jsonl"))
        verdict = receipt["audit"]
        if (partial != receipt["partial_event"] or len(raw_events) != receipt["event_count"]
            or verdict != transport.audit(raw_events, stamp["request"], verdict["timed_out"],
                                         verdict["transport_error"])):
            raise ValueError("Receipt disagrees with the recorded event stream")
        ident = verdict["response_id"]
        if ident in self.seen or verdict["actual_model"] not in (None, transport.MODEL) or (
                verdict["actual_effort"] not in (None, transport.EFFORT)):
            raise ValueError("Provider response identity, model or effort failed audit")
        if ident is not None:
            self.seen.add(ident)

    def interrupted_receipt(self, marker, stamp):
        stem = self.stream_path(marker)
        raw, partial = transport.read_events(stem.with_suffix(".events.jsonl"))
        worker_path = stem.with_suffix(".worker.json")
        worker = load(worker_path) if worker_path.exists() else {}
        # A missing durable receipt leaves the full parent-observed decision cost unknown.
        # Never issue the request again or admit a recovered output to the analysis.
        return {"request_id": stamp["request_id"], "request_hash": stamp["request_hash"],
                "interrupted": True, "elapsed_seconds": worker.get("elapsed_seconds"), "host_cpu_seconds": 0.,
                "worker": worker, "worker_cpu_seconds": worker.get("cpu_seconds"),
                "partial_event": partial, "event_count": len(raw),
                "audit": transport.audit(raw, stamp["request"], transport_error="HostInterrupted")}

    def factory(self, key, session, token, reserves):
        ident = design.episode_id(key)

        def policy(packet):
            index = packet["decision_index"]
            directory = self.base / ident
            directory.mkdir(exist_ok=True)
            marker = directory / f"d{index}.issued.json"
            request = transport.request_body(packet)
            stamp = {"request_id": f"{ident}.d{index}", "lock_hash": self.lock_hash,
                     "isolation_config_hash": self.isolation_hash,
                     "request_hash": digest(request), "request": request}
            receipt_path = self.receipt_path(marker)
            if marker.exists():
                if load(marker) != stamp:
                    raise ValueError("Resumed packet differs from the exact issued packet")
                if receipt_path.exists():
                    receipt = load(receipt_path)
                else:
                    receipt = self.interrupted_receipt(marker, stamp)
                    save(receipt_path, receipt)
                    self.audit_saved(marker, stamp, receipt)
            else:
                council(self.out)()
                if len(self.entries) >= self.maximum:
                    raise ValueError("Registered issuance ceiling reached")
                self.validate_stamp(marker, stamp)
                clean = type(session)()
                clean.trust_env = False
                clock, cpu = time.perf_counter(), time.process_time()
                access_token = token() if callable(token) else token
                issue(marker, stamp)
                self.entries[stamp["request_id"]] = stamp
                result = self.exchange(clean, access_token, request, self.stream_path(marker),
                                       self.frozen["transport"]["timeout_seconds"])
                receipt = {**result, "request_id": stamp["request_id"], "request_hash": stamp["request_hash"],
                           "exchange_seconds": result["elapsed_seconds"],
                           "elapsed_seconds": time.perf_counter() - clock,
                           "host_cpu_seconds": time.process_time() - cpu,
                           "interrupted": False}
                save(receipt_path, receipt)
                self.audit_saved(marker, stamp, receipt)
                status_code = (receipt.get("worker") or {}).get("http_status")
                if status_code in (401, 403, 404, 429):
                    save(self.out / "provider_pause.json", {"http_status": status_code,
                         "request_id": stamp["request_id"], "receipt_saved": True})
                    raise RuntimeError("Provider paused subscription collection")
            verdict = receipt["audit"]
            interrupted = receipt["interrupted"]
            if interrupted:
                reserves["decision"] = math.inf
            return {**verdict, "meter": {"model_calls": 1, "model_id": transport.MODEL,
                    "effort": transport.EFFORT, "request_id": stamp["request_id"],
                    "isolation_config_hash": self.isolation_hash, "cost_incomplete": interrupted,
                    "transport_error": verdict["transport_error"],
                    "client_worker_cpu_seconds": receipt["worker_cpu_seconds"],
                    "measured_policy_seconds": receipt["elapsed_seconds"] or 0.,
                    "measured_policy_cpu_seconds": receipt["host_cpu_seconds"],
                    **{k: verdict[k] for k in (*USAGE, "actual_model", "actual_effort")}}}
        return policy

    def inventory(self):
        output = []
        for request_id, stamp in sorted(self.entries.items()):
            episode, decision = request_id.rsplit(".", 1)
            receipt = self.base / episode / f"{decision}.receipt.json"
            output.append({"request_id": request_id, "request_hash": stamp["request_hash"],
                           "isolation_config_hash": stamp["isolation_config_hash"],
                           "receipt": str(receipt.relative_to(self.out)) if receipt.exists() else None,
                           "interrupted": load(receipt)["interrupted"] if receipt.exists() else None})
        return output


class Study:
    def __init__(self, out, frozen, manifest):
        self.out, self.frozen, self.manifest = out, frozen, manifest
        self.keys = design.schedule(manifest)
        self.targets = {r["target_id"]: r for r in manifest["targets"]}
        self.bank = design.public_bank()
        self.heads = load(design.PILOT / "surrogate/frozen.json")["heads"]
        self.selector = load(design.PILOT / "five_target/selector.json")
        self.physics = Physics(frozen["settings"], out / "private")
        self.pause = council(out)

    def folder(self, key):
        return self.out / "private" / "episodes" / design.episode_id(key)

    def episode(self, key, sessions=None, session=None, token=None, force=None):
        row = self.targets[key[0]]
        task, arm = row["task"], key[2]
        dest = self.folder(key)
        path = dest / "sealed.json"
        if path.exists():
            return load(path)
        self.pause()
        journal = Journal(dest / "work", design.episode_id(key))
        stage = ("replay" if force else "deployment_reference" if arm in design.DEPLOYMENT
                 else "canonical" if key[1] == design.CANONICAL else "anchor_repeat")
        scope = {"target_id": key[0], "task": task, "family": row["family"], "arm": arm,
                 "repeat_seed": key[1], "study_stage": stage, "canonical": key[1] == design.CANONICAL}
        target = row["target"]
        if arm in design.DEPLOYMENT:
            bundle, prep = journal.measure(stage, "seed_preparation", lambda: design.prepare_bundle(
                row, arm, self.bank, self.heads), scope)
        else:
            # Matched paths and replays physically reuse the per-target preparation.
            shared = Journal(self.out / "private" / "shared_starts" / key[0], key[0] + ".shared")
            bundle, origin = shared.measure("shared_mechanics", "seed_preparation",
                 lambda: design.prepare_bundle(row, "numerical", self.bank, self.heads),
                 {"target_id": key[0], "task": task, "family": row["family"], "study_only": True})
            prep = journal.record(stage, "shared_seed_preparation", origin["active_minutes"] * 60,
                                  origin["host_cpu_seconds"], scope,
                                  measurements={"physical_event_id": origin["event_id"], "virtual_charge": True})
        scope.update(seed_source=bundle[0][0], bundle_hash=digest(bundle), seed_hash=digest(bundle[0][1]))
        ref = self.frozen["calibration_components"][task]["workloads"][0]["component_minutes"]
        reserves = {"forward": ref["initial_forward"], "checker": ref["checker"]}
        policy = None
        if arm in LIVE:
            if sessions is None:
                raise ValueError("An agent episode requires the host dispatcher")
            reserves["decision"] = self.frozen["decision_reserve_minutes"]
            policy = sessions.factory(key, session, token, reserves)
            def restore_cutoff(event):
                if event.get("cost_incomplete"):
                    reserves["decision"] = math.inf
            journal.on_restored_policy = restore_cutoff
        elif arm == "learned":
            policy = development_selector.policy(self.selector, self.frozen["controller"])
        elif force:
            policy = forced_policy(force, self.frozen["controller"])
        decisions, handoffs = trajectory(task, target, bundle, self.frozen["caps_minutes"][task],
            self.frozen["controller"], policy, lambda g: self.physics.forward(task, g),
            lambda g: self.physics.verify(task, g, target), journal, scope, blind=arm == "blind",
            reserves=reserves, seed_events=(prep["event_id"],))
        journal.verify_consumed()
        by_packet = {digest(entry["value"]): entry["value"] for entry in
                     (load(file) for file in sorted(journal.directory.glob("*.json")))
                     if entry["event"]["kind"] == "packet"}
        for decision in decisions:
            event = journal.by_id[decision["decision_event"]]
            packet = by_packet[decision["packet_hash"]]
            decision["visible_packet"] = packet
            decision["request_id"] = event.get("request_id")
            decision["model_id"] = event.get("model_id")
            decision["effort"] = event.get("effort")
            decision["isolation_config_hash"] = event.get("isolation_config_hash")
        sealed = {"scope": scope, "start": {**scope, "bundle": bundle, "event_id": prep["event_id"]},
                  "decisions": decisions, "handoffs": handoffs, "ledger": journal.events}
        save(path, sealed)
        return sealed

    def replays(self, key, numerical):
        statuses = [r["status"] for r in numerical["handoffs"]]
        choice = numerical["decisions"][0]["choice"] if numerical["decisions"] else None
        first_action = choice["action"] if choice else None
        tested = {}
        if any(status != "verified_pass" for status in statuses):
            for action in design.REPLAY:
                if action != first_action:
                    tested[action] = self.episode((key[0], key[1], "forced_" + action), force=action)
        return tested

    def local(self):
        for key in self.keys:
            if key[2] not in LIVE:
                episode = self.episode(key)
                if key[1] == design.CANONICAL and key[2] == "numerical":
                    self.replays(key, episode)

    def status(self, sessions=None, status=None):
        records = sessions.inventory() if sessions is not None else []
        completed = sum((self.folder(key) / "sealed.json").exists() for key in self.keys)
        payload = {"status": status or ("episodes_sealed" if completed == len(self.keys) else "awaiting_host"),
                   "episodes_sealed": completed, "episodes_scheduled": len(self.keys),
                   "accepted_targets": len(self.targets), "issued_subscription_requests": len(records),
                   "audited_receipts": sum(row["receipt"] is not None for row in records),
                   "interrupted_receipts": sum(row["interrupted"] is True for row in records),
                   "authorized_call_ceiling": design.MAX_CALLS, "scorer_outputs_released": False}
        save(self.out / "progress.json", payload)
        save(self.out / "issuance.jsonl", records, rows=True)
        return payload


def prepare(lock=design.LOCK, out=design.OUT, seed=design.ROOT_SEED, *, draw=False, controls=False):
    """Freeze and exercise offline fixtures. Drawing and controls are explicit host options."""
    from .fixtures import run as fixtures

    lock, out = Path(lock), Path(out)
    with owner(out), threadpool_limits(limits=1):
        frozen = design.freeze(lock, seed)
        fixture_path = out / "offline_fixtures.json"
        if not fixture_path.exists():
            fixtures(frozen, fixture_path)
        frozen = preflight(lock, out, seed)
        if not draw and not (out / "private" / "manifest.json").exists():
            progress = {"status": "ready_for_host", "episodes_sealed": 0, "episodes_scheduled": 516,
                        "accepted_targets": 0, "issued_subscription_requests": 0,
                        "authorized_call_ceiling": design.MAX_CALLS, "scorer_outputs_released": False}
            save(out / "progress.json", progress)
            return progress
        if controls and not draw:
            raise ValueError("Use explicit --draw --controls for offline held-out execution")
        try:
            manifest = design.target_draws(out, frozen, council(out))
            study = Study(out, frozen, manifest)
            sessions = Sessions(out, frozen, study.keys)
            if controls:
                study.local()
        except CouncilPause:
            progress = {"status": "paused_for_council"}
            save(out / "progress.json", progress)
            return progress
        return study.status(sessions)


def run(session, token, *, lock=design.LOCK, out=design.OUT, seed=design.ROOT_SEED, results=design.RESULTS):
    """Host-only live dispatch on the existing approved subscription session."""
    from .score import release

    lock, out, results = Path(lock), Path(out), Path(results)
    with owner(out), threadpool_limits(limits=1):
        frozen = preflight(lock, out, seed)
        if (out / "scores.json").exists():
            return release(out, results, frozen)
        pause = council(out)
        study = tracker = None
        try:
            pause()
            access_token = token() if callable(token) else token
            response = session.get(API + "/models", headers={"Authorization": "Bearer " + access_token},
                                   timeout=30, allow_redirects=False)
            response.raise_for_status()
            available = [item for item in response.json()["models"]
                         if item.get("slug") == transport.MODEL and item.get("visibility") == "list"]
            save(out / "model_availability.json", {"expected": transport.MODEL,
                 "catalog_matches": len(available), "effort": transport.EFFORT})
            if len(available) != 1:
                raise ValueError("Exact registered subject model is unavailable")
            manifest = design.target_draws(out, frozen, pause)
            study = Study(out, frozen, manifest)
            tracker = Sessions(out, frozen, study.keys)
            study.status(tracker, "running")
            for key in study.keys:
                episode = study.episode(key, tracker, session, token)
                if key[1] == design.CANONICAL and key[2] == "numerical":
                    study.replays(key, episode)
                if key[2] in LIVE:
                    study.status(tracker, "running")
        except CouncilPause:
            if study is not None:
                return study.status(tracker, "paused_for_council")
            save(out / "progress.json", {"status": "paused_for_council"})
            return {"status": "paused_for_council"}
        except Exception as exc:
            if study is not None:
                study.status(tracker, "host_run_stopped")
            save(out / "host_failure.json", {"error_type": type(exc).__name__})
            raise
        study.status(tracker, "auditing")
        return release(out, results, frozen, study=study, sessions=tracker)
