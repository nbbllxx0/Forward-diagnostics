"""Durable evaluator records and single-writer ownership."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import time

from inverse_repair.harness import Ledger, digest


def load(path):
    return json.loads(path.read_bytes())


def save(path, value, *, rows=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        scratch = Path(file.name)
        try:
            if rows:
                for row in value:
                    file.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            else:
                json.dump(value, file, allow_nan=False, indent=2)
                file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            file.close()
            os.replace(scratch, path)
        finally:
            scratch.unlink(missing_ok=True)


def issue(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, allow_nan=False)
        file.flush()
        os.fsync(file.fileno())


@contextmanager
def owner(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer").open("a+b") as file:
        file.seek(0)
        if not file.read(1):
            file.write(b"1")
            file.flush()
        file.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Journal(Ledger):
    """Return already incurred operations at their original cost when resuming."""
    def __init__(self, directory, namespace):
        directory.mkdir(parents=True, exist_ok=True)
        super().__init__(directory)
        self.directory = directory
        self.namespace = namespace
        self.on_restored_policy = None

    def next(self, stage, kind, scope):
        number = len(self.events) + 1
        path = self.directory / f"{number:06d}.json"
        signature = digest([stage, kind, scope])
        prior = load(path) if path.exists() else None
        if prior is not None and prior["signature"] != signature:
            raise ValueError(f"Operation journal mismatch in {self.namespace}, operation {number}")
        return path, signature, prior

    def take(self, entry):
        event = entry["event"]
        if event["event_id"] != f"{self.namespace}:{len(self.events) + 1:06d}":
            raise ValueError("Unexpected operation event identity")
        self.events.append(event)
        self.by_id[event["event_id"]] = event
        return entry["value"], event

    def record(self, stage, kind, elapsed, cpu, scope=None, result=None, measurements=None):
        path, signature, prior = self.next(stage, kind, scope)
        if prior is not None:
            return self.take(prior)[1]
        measurements = measurements or {}
        if measurements.get("fees_usd", 0) != 0:
            raise ValueError("Only zero-incremental-fee subscription work is authorized")
        event = {"event_id": f"{self.namespace}:{len(self.events) + 1:06d}",
                 "stage": (scope or {}).get("study_stage", stage), "kind": kind,
                 "active_minutes": elapsed / 60, "scalar_minutes": elapsed / 60,
                 "host_cpu_seconds": cpu, "gpu_seconds": 0, "fees_usd": 0,
                 **(scope or {}), **measurements}
        if isinstance(result, dict):
            event.update(mechanics_solves=result.get("mechanics_solves", 0),
                         converged=result.get("converged", result.get("status") in ("solved", "verified_pass")),
                         solver_cpu_seconds=sum(level.get("solver_cpu_seconds") or 0
                                                for level in result.get("levels", [])))
        entry = {"signature": signature, "value": result, "event": event}
        save(path, entry)
        return self.take(entry)[1]

    def measure(self, stage, kind, operation, scope=None):
        _, _, prior = self.next(stage, kind, scope)
        if prior is not None:
            if kind == "policy" and self.on_restored_policy is not None:
                self.on_restored_policy(prior["event"])
            return self.take(prior)
        wall, cpu = time.perf_counter(), time.process_time()
        result = operation()
        meter = dict(result.get("meter", {})) if isinstance(result, dict) else {}
        elapsed = meter.pop("measured_policy_seconds", time.perf_counter() - wall)
        consumed = meter.pop("measured_policy_cpu_seconds", time.process_time() - cpu)
        return result, self.record(stage, kind, elapsed, consumed, scope, result, meter)

    def verify_consumed(self):
        if (self.directory / f"{len(self.events) + 1:06d}.json").exists():
            raise ValueError(f"Unconsumed operations in {self.namespace}")
