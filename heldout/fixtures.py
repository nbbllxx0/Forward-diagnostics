"""Offline fixtures for issuance, exact resume, schedule and registered scoring."""
import json
from pathlib import Path
import tempfile

from inverse_repair import linkage, scored_transport as transport
from inverse_repair.fixtures import run_fixtures as common_fixtures
from inverse_repair.harness import digest, trajectory
from inverse_repair.packet import make_packet
from inverse_repair.precision import paired
from inverse_repair.scored_fixtures import (ALTERNATE, CONTROLLER, FixtureSession, GEOMETRY,
                                            TARGET, run as transport_fixtures)

from . import design
from .io import Journal, issue, owner, save
from .runner import Sessions
from .score import pair_counts, verify_checkpoint


def run(frozen, path):
    common = common_fixtures(frozen["controller"])
    wire = transport_fixtures(path.parent)
    targets = [{"target_id": f"fixture-{i}", "anchor": i % 10 == 0} for i in range(60)]
    keys = design.schedule({"targets": targets})
    assert len(keys) == 516 and len(set(keys)) == 516
    assert sum(key[2] in ("aware", "blind") for key in keys) * 2 == design.MAX_CALLS
    assert sum(key[2] in design.DEPLOYMENT for key in keys) == 180
    assert paired(0, 0, 60)[1] < 0 < paired(0, 0, 60)[2]
    assert pair_counts([True, False, True, False], [True, False, False, True]) == {
        "wins": 1, "losses": 1, "both_pass": 1, "both_fail": 1, "paired_targets": 4, "gain_points": 0.0}
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        dest = Path(scratch)
        key1 = ("fixture-0", 43101, "blind")
        key2 = ("fixture-0", 43101, "aware")
        packet = make_packet("linkage", TARGET, .3, 1,
            [{"id": "g0", "coordinates": GEOMETRY, "provenance": "catalogue"},
             {"id": "g1", "coordinates": ALTERNATE, "provenance": "inverse_fit"}], {}, True, CONTROLLER["radii"])
        fake_host = FixtureSession()
        with owner(dest):
            try:
                with owner(dest):
                    raise AssertionError("Two writers acquired ownership")
            except OSError:
                pass
            session = Sessions(dest, frozen, keys)
            policy = session.factory(key1, fake_host, "fixture-only", {})
            first = policy(packet)
            assert first["decision"]["action"] == "restart"
            assert first["meter"]["input_tokens"] == 7
            def no_exchange(*_):
                raise AssertionError("Previously issued request dispatched again")
            resumed = Sessions(dest, frozen, keys, no_exchange)
            assert resumed.factory(key1, fake_host, "fixture-only", {})(packet) == first
            directory = resumed.base / design.episode_id(key2)
            directory.mkdir()
            marker = directory / "d1.issued.json"
            request = transport.request_body(packet)
            issue(marker, {"request_id": design.episode_id(key2) + ".d1", "lock_hash": digest(frozen),
                           "isolation_config_hash": digest(frozen["transport"]),
                           "request_hash": digest(request), "request": request})
            resumed = Sessions(dest, frozen, keys, no_exchange)
            reserves = {}
            failed = resumed.factory(key2, fake_host, "fixture-only", reserves)(packet)
            assert failed["invalid_output"] and failed["meter"]["cost_incomplete"]
            assert reserves["decision"] == float("inf") and len(resumed.inventory()) == 2

        calls = []
        def choose(packet):
            calls.append(packet["decision_index"])
            return {"action": "restart" if packet["decision_index"] == 1 else "stop",
                    "nominate": "action_result" if packet["decision_index"] == 1 else "g0", "evidence": "rules"}

        def measure(journal):
            result = trajectory("linkage", TARGET, [("catalogue", GEOMETRY), ("inverse_fit", ALTERNATE)],
                (.3, .6), CONTROLLER, choose, linkage.forward, lambda g: linkage.check(g, TARGET), journal, {})
            journal.verify_consumed()
            return result

        original = Journal(dest / "resume", "fixture")
        first_decisions, first_handoffs = measure(original)
        resumed_journal = Journal(dest / "resume", "fixture")
        again_decisions, again_handoffs = measure(resumed_journal)
        assert calls == [1, 2]
        assert digest(first_decisions) == digest(again_decisions)
        assert digest(first_handoffs) == digest(again_handoffs)
        assert original.events == resumed_journal.events
        verify_checkpoint(json.loads(json.dumps(again_handoffs)), resumed_journal.by_id)
        changed = dict(packet, public_checkpoint_cap=.4)
        try:
            resumed.factory(key1, fake_host, "fixture-only", {})(changed)
        except ValueError:
            pass
        else:
            raise AssertionError("An issued packet was allowed to change")
    report = {"passed": True, "lock_hash": digest(frozen), "live_model_calls": 0, "common": common,
              "transport": wire, "scheduled_episodes": len(keys), "maximum_model_calls": design.MAX_CALLS,
              "resume": {"exclusive_writer": True, "receipt_reused": True, "orphan_issue_never_reissued": True,
                         "journal_exact_costs": True, "packet_changes_rejected": True},
              "paired_interval_retains_uncertainty": True}
    save(path, report)
    return report
