"""Versioned decision packets and public action grammar."""
import json
from dataclasses import dataclass

import numpy as np

from .geometry import BOUNDS, NAMES, RULES


ACTIONS = ("repair_small", "repair_medium", "repair_large", "repair_derivative_free", "restart", "stop")
ACTION_RESULT = "action_result"
DIAGNOSTIC_IDS = ("forward", "residual", "convergence", "admissibility", "probes", "agreement")
PRECONDITIONS = {
    "repair_small": "An evaluated current geometry is required. Bound the normalized step at the small radius.",
    "repair_medium": "An evaluated current geometry is required. Bound the normalized step at the medium radius.",
    "repair_large": "An evaluated current geometry is required. Bound the normalized step at the large radius.",
    "repair_derivative_free": "An evaluated current geometry is required. Use a fixed coordinate search.",
    "restart": "Use the supplied alternate. Its first evaluation incurs the normal deployment cost.",
    "stop": "End decisions. Nominate an already evaluated geometry or record no handoff.",
}


@dataclass(frozen=True)
class Decision:
    action: str
    nominate: str | None
    evidence: str | None = None


def output(value, eligible):
    if not isinstance(value, dict) or set(value) != {"action", "nominate", "evidence"}:
        return None
    if value["action"] not in ACTIONS or value["nominate"] not in (*eligible, ACTION_RESULT, None):
        return None
    if value["action"] == "stop" and value["nominate"] == ACTION_RESULT:
        return None
    if value["evidence"] is not None and not isinstance(value["evidence"], str):
        return None
    return Decision(**value)


def make_packet(task, target, cap, index, geometries, diagnostic, blind, radii=None):
    data = {
        "schema": "inverse-repair/2", "task": task, "target": list(target),
        "public_checkpoint_cap": cap, "decision_index": index,
        "coordinates": NAMES[task], "bounds": BOUNDS[task],
        "rules": RULES[task], "action_menu": dict((name, PRECONDITIONS[name]) for name in ACTIONS),
        "nomination_choices": {"candidate_id": "A previously evaluated candidate ID from the episode.",
                               "action_result": "The designated output of the selected action, pending evaluation.",
                               "null": "No handoff. Clears the previous committed nomination."},
        "geometries": [{"id": c["id"], "coordinates": list(c["coordinates"]), "provenance": c["provenance"]}
                       for c in geometries],
        "observations": {"rules": RULES[task], "target": list(target)},
    }
    data["observations"].update((c["id"], list(c["coordinates"])) for c in geometries)
    if radii is not None:
        names = ("repair_small", "repair_medium", "repair_large", "repair_derivative_free")
        data["normalized_repair_radii"] = dict(zip(names, (*radii, radii[0])))
    if not blind:
        data["observations"].update((key, diagnostic[key]) for key in DIAGNOSTIC_IDS
                                    if diagnostic.get(key) is not None)
    return data


def packet_bytes(packet):
    return json.dumps(packet, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()


def evidence_status(reference, packet, blind):
    if reference is None:
        return "ABSENT"
    if blind and reference in DIAGNOSTIC_IDS:
        return "MASKED"
    if reference in packet["observations"]:
        return "PRESENT"
    return "ABSENT" if reference in DIAGNOSTIC_IDS else "INVALID"


def residual(task, response, target, objective=False):
    y = np.asarray(response) - target
    if task == "airfoil":
        return y / 0.02
    return y / (0.01 if task == "cell" else 0.015)


def maximum(task, signed):
    if task == "linkage":
        return float(np.linalg.norm(signed.reshape(-1, 2), axis=1).max())
    return float(np.max(abs(signed)))


def forward_pass(task, evaluation, target):
    response = evaluation.get("response")
    return bool(evaluation.get("converged") and evaluation.get("operable", True) and response is not None
                and maximum(task, residual(task, response, target)) <= 1)
