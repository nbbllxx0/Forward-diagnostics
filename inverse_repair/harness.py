"""Private event ledger and serialized deployment episode."""
import json
import time
from dataclasses import asdict, dataclass
from hashlib import sha256

from .controller import best_candidate, derivative_free, local, numerical_policy
from .packet import ACTION_RESULT, evidence_status, forward_pass, make_packet, maximum, output, residual


def digest(value):
    return sha256(json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Ledger:
    def __init__(self, out, fee_minutes_per_dollar=None):
        self.path = out / "ledger.jsonl"
        self.fee_minutes_per_dollar = fee_minutes_per_dollar
        self.events = []
        self.by_id = {}

    def record(self, stage, kind, elapsed, cpu, scope=None, result=None, measurements=None):
        measures = {} if measurements is None else measurements
        fee = measures.get("fees_usd", 0)
        if fee and self.fee_minutes_per_dollar is None:
            raise ValueError("Fee-minute conversion requires author approval.")
        event = {
            "event_id": f"e{len(self.events)+1:06d}", "stage": stage, "kind": kind,
            "active_minutes": elapsed / 60, "host_cpu_seconds": cpu, "gpu_seconds": 0,
            "fees_usd": fee, "scalar_minutes": elapsed / 60 + (fee or 0) * (self.fee_minutes_per_dollar or 0),
            **(scope or {}), **measures,
        }
        if isinstance(result, dict):
            levels = result.get("levels", [])
            event["solver_cpu_seconds"] = sum(level.get("solver_cpu_seconds") or 0 for level in levels)
            event["converged"] = result.get("converged", result.get("status") in ("solved", "verified_pass"))
            event["mechanics_solves"] = result.get("mechanics_solves", 0)
        self.events.append(event)
        self.by_id[event["event_id"]] = event
        append(self.path, event)
        return event

    def measure(self, stage, kind, operation, scope=None):
        wall, cpu = time.perf_counter(), time.process_time()
        result = operation()
        measures = result.get("meter", {}) if isinstance(result, dict) else {}
        event = self.record(stage, kind, time.perf_counter() - wall, time.process_time() - cpu,
                            scope, result, measures)
        return result, event

    def cost(self, ids):
        return sum(self.by_id[key]["scalar_minutes"] for key in dict.fromkeys(ids))


def append(path, record):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


class PrivateCutoff(Exception):
    pass


@dataclass(frozen=True)
class Nomination:
    candidate_id: str | None
    geometry: tuple | None
    geometry_hash: str | None
    prefix_event_ids: tuple
    forward_pass: bool
    stop_cause: str
    fallback_reason: str | None


def eligible(result):
    return bool(result and result.get("converged") and result.get("operable", True)
                and result.get("response") is not None)


def trajectory(task, target, starts, caps, settings, policy, forward, verify, ledger, outfit,
               blind=False, reserves=None, seed_events=()):
    """Verify immutable checkpoints only after their full policy trajectory has sealed."""
    reserves = reserves or {}
    prefix = list(seed_events)
    candidates = [{"id": f"g{i}", "coordinates": list(g), "provenance": label}
                  for i, (label, g) in enumerate(starts)]
    observations, decisions, frozen = {}, [], []
    previous, current, alternate_used = None, "g0", False
    last_nomination, cause = None, "decision_limit"
    cutoff = False
    private_cap = caps[1]

    def ensure(kind):
        if private_cap is not None and ledger.cost(prefix) + reserves.get(kind, 0.) + reserves.get("checker", 0.) > private_cap:
            raise PrivateCutoff(kind)

    def evaluate(geometry, kind):
        ensure("forward")
        result, event = ledger.measure("numerical_screen", kind, lambda: forward(geometry), outfit)
        prefix.append(event["event_id"])
        return result

    def freeze(candidate_id, why, fallback=None):
        entry = next((c for c in candidates if c["id"] == candidate_id), None)
        geometry = None if entry is None else tuple(entry["coordinates"])
        return Nomination(candidate_id, geometry, None if geometry is None else digest(geometry),
                          tuple(prefix), bool(entry and forward_pass(task, observations[candidate_id], target)),
                          why, fallback)

    try:
        observations["g0"] = evaluate(candidates[0]["coordinates"], "initial_forward")
    except PrivateCutoff:
        cause, cutoff = "private_initial_cutoff", True

    for index, cap in enumerate(caps, 1):
        if cutoff or cause == "policy_stop":
            frozen.append(freeze(last_nomination, cause, "no_decision_carry_forward"))
            continue

        diagnostic = {
            "forward": {key: value.get("response") for key, value in observations.items()},
            "residual": {key: residual(task, value["response"], target).tolist()
                         for key, value in observations.items() if value.get("response") is not None},
            "convergence": {key: value.get("converged") for key, value in observations.items()},
            "admissibility": {key: value.get("operable", True) for key, value in observations.items()},
            "probes": previous.get("probes") if previous else None,
            "agreement": ({key: previous[key] for key in ("agreement", "condition", "accepted")}
                          if previous else None),
        }
        fallback = None
        decision = None
        record = None
        try:
            ensure("decision")
            packet, event = ledger.measure("numerical_screen", "packet", lambda: make_packet(
                task, target, cap, index, candidates, diagnostic, blind, settings["radii"]), outfit)
            prefix.append(event["event_id"])
            ensure("decision")
            def choose():
                if policy is None:
                    view = packet["observations"]
                    available = {key: {"response": response, "converged": view["convergence"][key],
                                       "operable": view["admissibility"][key]}
                                 for key, response in view["forward"].items()}
                    last_repair = {**view["agreement"], "probes": view.get("probes")} if "agreement" in view else None
                    result = numerical_policy(task, target, available, "g1" in available, last_repair, settings, index)
                    return asdict(result)
                return policy(packet)

            raw, event = ledger.measure("numerical_screen", "policy", choose, outfit)
            prefix.append(event["event_id"])
            failure = next((key for key in ("attempted_tool_use", "timed_out", "invalid_output")
                            if isinstance(raw, dict) and raw.get(key)), None)
            if failure is None:
                decision = output(raw.get("decision", raw) if isinstance(raw, dict) else raw, observations)
            failure = failure or ("invalid_output" if decision is None else None)
            record = {**outfit, "decision_index": index, "public_checkpoint_cap": cap,
                      "visible_observation_ids": list(packet["observations"]), "packet_hash": digest(packet),
                      "choice": None if decision is None else asdict(decision), "failure": failure,
                      "evidence_status": evidence_status(None if decision is None else decision.evidence, packet, blind),
                      "shared_residual": diagnostic["residual"], "decision_event": event["event_id"]}
            decisions.append(record)
            if decision is None:
                nomination = freeze(last_nomination, cause, failure)
                record.update(resolved_nomination_hash=nomination.geometry_hash, fallback_reason=failure)
                frozen.append(nomination)
                continue

            trials = []

            def trial(geometry, kind):
                result = evaluate(geometry, kind)
                if kind == "trial":
                    trials.append((geometry, result))
                return result

            action = decision.action
            designated = None
            if action == "stop":
                cause = "policy_stop"
            elif action == "restart":
                if not alternate_used:
                    observations["g1"] = evaluate(candidates[1]["coordinates"], "restart_forward")
                    alternate_used = True
                current, previous = "g1", None
                designated = "g1"
            else:
                start, cpu, first = time.perf_counter(), time.process_time(), len(prefix)
                geometry = next(c["coordinates"] for c in candidates if c["id"] == current)
                base = observations[current]
                try:
                    if action == "repair_derivative_free":
                        derivative_free(task, target, geometry, trial, settings["radii"][0])
                        previous = None
                    else:
                        radius = dict(zip(("repair_small", "repair_medium", "repair_large"), settings["radii"]))[action]
                        previous, _ = local(task, target, geometry, base, trial, settings, radius, previous)
                    if trials:
                        def rank(trial):
                            result = trial[1]
                            return maximum(task, residual(task, result["response"], target)) if eligible(result) else float("inf")
                        geometry, result = min(trials, key=rank)
                        designated = f"g{len(candidates)}"
                        candidates.append({"id": designated, "coordinates": geometry, "provenance": action})
                        observations[designated] = result
                        if previous is None:
                            current = best_candidate(task, target, observations) or current
                        elif previous["accepted"]:
                            current = designated
                finally:
                    work = [ledger.by_id[key] for key in prefix[first:]]
                    event = ledger.record("numerical_screen", "repair_overhead",
                        max(0., time.perf_counter() - start - 60 * sum(e["active_minutes"] for e in work)),
                        max(0., time.process_time() - cpu - sum(e["host_cpu_seconds"] for e in work)), outfit)
                    prefix.append(event["event_id"])

            record["designated_candidate"] = designated
            candidate_id = designated if decision.nominate == ACTION_RESULT else decision.nominate
            if decision.nominate is None:
                last_nomination = None
            elif eligible(observations.get(candidate_id)):
                last_nomination = candidate_id
            else:
                fallback = "ineligible_action_result" if decision.nominate == ACTION_RESULT else "ineligible_prior_candidate"
        except PrivateCutoff as err:
            cutoff, cause = True, f"private_cutoff:{err}"
            fallback = "private_cutoff_carry_forward"
            if decision is not None and decision.nominate is None:
                last_nomination = None

        nomination = freeze(last_nomination, cause, fallback)
        if record is not None:
            record.update(resolved_nomination_hash=nomination.geometry_hash, fallback_reason=fallback)
        frozen.append(nomination)

    handoffs = []
    for index, (cap, nomination) in enumerate(zip(caps, frozen), 1):
        ids = list(nomination.prefix_event_ids)
        checked = None
        if nomination.geometry is not None:
            if cap is not None and ledger.cost(ids) + reserves.get("checker", 0.) > cap:
                status = "over_cap_handoff" if ledger.cost(ids) > cap else "unresolved_verification"
            else:
                checked, event = ledger.measure("numerical_screen", "checker", lambda: verify(nomination.geometry), outfit)
                ids.append(event["event_id"])
                status = checked["status"]
        else:
            status = "no_nomination"
        cost = ledger.cost(ids)
        if cap is not None and nomination.geometry is not None and cost > cap:
            status = "over_cap_handoff"
        handoffs.append({**outfit, **asdict(nomination), "checkpoint": index, "cap": cap, "checker": checked,
                         "status": status, "event_ids": ids, "deployment_minutes": cost,
                         "cost_qualified": None if cap is None else status == "verified_pass"})
    return decisions, handoffs
