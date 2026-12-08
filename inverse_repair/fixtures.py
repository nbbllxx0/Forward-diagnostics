"""Inspect masking, private cutoff, measurement and mechanics before live access."""
import tempfile
import json
from pathlib import Path

import numpy as np

from .airfoil import guard_status
from .cell_check import assemble
from .cell_forward import raster
from .geometry import geometry_ok
from .harness import Ledger, digest, trajectory
from .host_runner import audit_session
from .linkage import forward, check, cycle
from .packet import ACTIONS, DIAGNOSTIC_IDS, evidence_status, make_packet, packet_bytes
from .precision import paired


def run_fixtures(controller):
    g = [.17, .87, .72, .50, .12]
    alt = [.18, .90, .75, .53, .10]
    target = forward(g)["response"]
    starts = [("catalogue", g), ("inverse", alt)]
    public_history = [{"id": "g0", "coordinates": g, "provenance": "catalogue"}]
    variants = [{"forward": target, "residual": [0.] * 24, "convergence": True,
                 "admissibility": True, "probes": [0.17], "agreement": 0.98,
                 "elapsed": 0.1, "affordable": True, "remaining": 0.9},
                {"convergence": False, "elapsed": 5., "affordable": False, "remaining": 0.001}]
    blind = [make_packet("linkage", target, 1., 2, public_history, variant, True) for variant in variants]
    assert packet_bytes(blind[0]) == packet_bytes(blind[1])
    for variant in variants:
        packet = make_packet("linkage", target, 1., 2, public_history, variant, False)
        assert tuple(packet["action_menu"]) == tuple(blind[0]["action_menu"]) == ACTIONS
        assert all(key not in packet_bytes(packet) for key in (b'elapsed', b'affordable', b'remaining'))
    assert not set(DIAGNOSTIC_IDS) & blind[0]["observations"].keys()
    assert evidence_status("forward", blind[1], True) == "MASKED"
    assert evidence_status("rules", blind[1], True) == "PRESENT"
    assert evidence_status("wrong", blind[1], True) == "INVALID"
    assert evidence_status("probes", packet, False) == "ABSENT"

    with tempfile.TemporaryDirectory(dir=Path("runs")) as temp:
        ledger = Ledger(Path(temp))
        sent, call_order = [], []
        def agent(packet):
            sent.append(packet)
            call_order.append("policy")
            return {"action": "restart", "nominate": "g0", "evidence": "rules"}
        def verified(g):
            call_order.append("verify")
            return check(g, target)
        def synthetic_forward(g):
            return forward(g)
        d, h = trajectory("linkage", target, starts, (1., 2.), controller, agent,
                          synthetic_forward, verified, ledger, {}, blind=True)
        assert len(d) == 2 and [row["status"] for row in h] == ["verified_pass", "verified_pass"]
        assert call_order == ["policy", "policy", "verify", "verify"]
        assert h[0]["geometry_hash"] == h[1]["geometry_hash"]
        first_check = h[0]["event_ids"][-1]
        assert first_check not in h[1]["event_ids"]
        assert h[0]["deployment_minutes"] == ledger.cost(h[0]["event_ids"])
        before = len(sent)
        d, h = trajectory("linkage", target, starts, (.3, 1.), controller, agent,
                          synthetic_forward, verified, ledger, {}, blind=True,
                          reserves={"forward": .05, "decision": 1.01})
        assert not d and len(sent) == before and all(row["status"] == "no_nomination" for row in h)

        class FixtureLedger(Ledger):
            def __init__(self, directory, first_forward):
                super().__init__(directory)
                self.first_forward = first_forward

            def record(self, stage, kind, elapsed, cpu, scope=None, result=None, measurements=None):
                if kind == "initial_forward":
                    elapsed = self.first_forward
                return super().record(stage, kind, elapsed, cpu, scope, result, measurements)

        before = len(sent)
        slow = FixtureLedger(Path(temp), 58.)
        d, h = trajectory("linkage", target, starts, (.3, 1.), controller, agent,
                          synthetic_forward, verified, slow, {}, blind=True, reserves={"forward": .05})
        assert len(d) == 1 and len(sent) == before + 1
        assert all(row["stop_cause"] == "private_cutoff:forward" for row in h)
        assert not any(event["kind"] == "checker" for event in slow.events)

        comparisons = []
        for elapsed, failed in ((0.1, False), (4., True)):
            fixtures_ledger = FixtureLedger(Path(temp), elapsed)
            before = len(sent)
            def different_forward(geometry):
                if failed and geometry == g:
                    return {"response": None, "converged": False, "reason": "fixture_solver_failure"}
                return forward(geometry)
            trajectory("linkage", target, starts, (.4, 1.), controller, agent,
                       different_forward, verified, fixtures_ledger, {}, blind=True, reserves={"forward": .05})
            comparisons.append(list(map(packet_bytes, sent[before:])))
        assert len(comparisons[0]) == len(comparisons[1]) == 2
        assert comparisons[0] == comparisons[1]

        checkpoint_records = []
        for label, spend in (("distinct_action_results", 0.), ("first_prefix_over_lower_cap", 25.)):
            scripted = FixtureLedger(Path(temp), spend)
            before = len(sent)
            call_order.clear()
            def nominate_own_result(packet):
                sent.append(packet)
                call_order.append("policy")
                action = "restart" if packet["decision_index"] == 1 else "repair_medium"
                return {"action": action, "nominate": "action_result", "evidence": "rules"}

            def scripted_verifier(geometry):
                call_order.append("verify")
                return {"status": "property_or_path_failure" if list(geometry) == alt else "verified_pass"}

            d, h = trajectory("linkage", target, starts, (.3, 1.), controller, nominate_own_result,
                              forward, scripted_verifier, scripted, {}, blind=True)
            public = [packet["public_checkpoint_cap"] for packet in sent[before:]]
            assert len(d) == len(public) == 2 and public == [.3, 1.]
            assert [row["candidate_id"] for row in h] == ["g1", "g2"]
            hashes = [row["geometry_hash"] for row in h]
            assert hashes == [digest(alt), digest(h[1]["geometry"])] and hashes[0] != hashes[1]
            assert [row["resolved_nomination_hash"] for row in d] == hashes
            assert [row["status"] for row in h] == [
                "over_cap_handoff" if spend else "property_or_path_failure", "verified_pass"]
            assert call_order == (["policy", "policy", "verify"] if spend else
                                  ["policy", "policy", "verify", "verify"])
            assert set(h[0]["prefix_event_ids"]) < set(h[1]["prefix_event_ids"])
            assert (scripted.cost(h[0]["prefix_event_ids"]) > .3) == bool(spend)
            assert h[1]["deployment_minutes"] == scripted.cost(h[1]["event_ids"]) <= 1.
            assert len(set(h[1]["event_ids"]) - set(h[1]["prefix_event_ids"])) == 1
            assert not set(h[0]["event_ids"]).difference(h[0]["prefix_event_ids"]).intersection(h[1]["event_ids"])
            checkpoint_records.append({"case": label, "request_count": len(d), "public_caps": public,
                "nomination_hashes": hashes, "prefix_minutes": [scripted.cost(r["prefix_event_ids"]) for r in h],
                "charged_event_ids": [row["event_ids"] for row in h], "outcomes": [row["status"] for row in h]})

        for failure in ("attempted_tool_use", "timed_out", "invalid_output"):
            def failing(packet):
                if packet["decision_index"] == 1:
                    return {"action": "restart", "nominate": "g0", "evidence": "rules"}
                return {failure: True, "decision": {"action": "stop", "nominate": None, "evidence": None}}
            d, h = trajectory("linkage", target, starts, (.3, 1.), controller, failing,
                              forward, verified, Ledger(Path(temp)), {}, blind=True)
            assert d[1]["failure"] == h[1]["fallback_reason"] == failure
            assert d[1]["choice"] is None and h[0]["geometry_hash"] == h[1]["geometry_hash"] == digest(g)

    homogeneous = np.array([1., 1., 1/2.6])
    np.testing.assert_allclose(raster([.07]*4, 9, .3, homogeneous=True)["response"], homogeneous, atol=1e-12)
    np.testing.assert_allclose(assemble([.07]*4, 9, .3, homogeneous=True)["response"], homogeneous, atol=1e-12)
    first = assemble([.05,.08,.09,.10], 16, .3)
    swapped = assemble([.08,.05,.09,.10], 16, .3)
    np.testing.assert_allclose(first["response"], np.array(swapped["response"])[[1,0,2]], atol=1e-9)
    assert geometry_ok("cell", [.12]*4)
    assert not geometry_ok("cell", [.15,.12,.12,.12])
    assert guard_status([.011], [.012], [0.], [.01])["status"] == "unresolved_verification"
    assert guard_status([.005], [.007], [0.], [.01])["status"] == "verified_pass"
    assert guard_status([.018], [.017], [0.], [.01])["status"] == "property_or_path_failure"
    assert check(g, target)["status"] == "verified_pass"
    assert check(g, np.asarray(target)+.02)["status"] == "property_or_path_failure"
    assert check([.25, .70, .55, .5, 0.], target)["status"] == "invalid_geometry"
    failure = check([.24, .70, .55, .5, 0.], target)
    assert failure["reason"] == "full_cycle_transmission"
    assert cycle(.26, .70, .55)["reason"] == "full_cycle_closure"
    # The prescribed indexing contains both exact extrema. A phase-shifted sparse
    # grid demonstrates the failure that an analytic check prevents for other grids.
    a, b, c = .24, .70, .565
    midpoint_angles = np.deg2rad(np.arange(15., 360., 30.))
    sampled_distances_squared = 1 + a*a - 2*a*np.cos(midpoint_angles)
    sampled = np.rad2deg(np.arccos((b*b + c*c - sampled_distances_squared) / (2*b*c)))
    assert sampled.max() < 155 < max(cycle(a, b, c)["transmission_angles"])
    assert paired(0, 0, 60)[1] < 0 < paired(0, 0, 60)[2]
    schedule = {"model": "gpt-6.1-sol", "label": "aware"}
    response = json.dumps({"action": "stop", "nominate": "g0", "evidence": "rules"})
    events = [{"type": "thread.started", "thread_id": "fixture"}, {"type": "turn.started"},
              {"type": "item.completed", "item": {"type": "agent_message", "text": response}},
              {"type": "turn.completed", "model": schedule["model"], "usage": {"input_tokens": 5}}]
    session = {"stdout": "\n".join(map(json.dumps, events)), "exit_code": 0, "timed_out": False}
    validated = audit_session(session, schedule, {})
    assert validated["decision"] == json.loads(response) and validated["output_tokens"] is None
    tool = json.dumps({"type": "item.started", "item": {"type": "command_execution"}})
    assert audit_session({**session, "stdout": session["stdout"] + "\n" + tool}, schedule, {})["attempted_tool_use"]
    assert audit_session({**session, "timed_out": True}, schedule, {})["decision"] is None
    assert audit_session({**session, "stdout": "malformed"}, schedule, {})["invalid_output"]
    return {"packet_masking": True, "action_menu_parity": True, "private_cutoff": True,
            "verifier_isolation": True, "checkpoint_cost": True, "cell_reference": True,
            "linkage_reference": True, "guard_outcomes": True, "zero_discordance_uncertainty": True,
            "issued_decision_failure_handling": True, "session_event_validation": True,
            "checkpoint_precommitment": checkpoint_records}
