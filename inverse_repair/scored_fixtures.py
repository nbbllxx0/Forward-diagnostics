"""Network-free fixtures for the exact scored transport and common ledger."""
import json
import tempfile
import time
from pathlib import Path

from . import linkage, scored_transport as transport
from .harness import Ledger, digest, trajectory
from .packet import ACTIONS, DIAGNOSTIC_IDS, make_packet


GEOMETRY = [.17, .87, .72, .50, .12]
ALTERNATE = [.18, .90, .75, .53, .10]
TARGET = linkage.forward(GEOMETRY)["response"]
CONTROLLER = {"probe_fraction": .04, "regularization": .05, "minimum_agreement": .1,
              "good_agreement": .65, "stop_residual": .6, "maximum_condition": 10000.,
              "radii": [.1, .22, .4]}


class FixtureStream:
    status_code = 200

    def __init__(self, request, variant):
        self.request, self.variant = request, variant

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def iter_lines(self):
        def frame(event):
            return (b"data: " + json.dumps(event).encode(), b"")

        request = self.request
        packet = json.loads(request["input"][0]["content"])
        index = packet["decision_index"]
        identity = f"fixture-{index}"
        yield from frame({"type": "response.created", "response": {"id": identity}})
        if self.variant == "trickle":
            while True:
                time.sleep(.03)
                yield from frame({"type": "response.in_progress", "response": {"id": identity}})
        if self.variant == "tool_event":
            yield from frame({"type": "response.output_item.added", "item": {"type": "function_call"}})
        choice = {"action": "restart" if index == 1 else "stop", "nominate": "g0", "evidence": "rules"}
        decision = json.dumps(choice)
        if self.variant == "bad_output":
            decision = '{"action":"stop","action":"restart","nominate":"g0","evidence":null}'
        if self.variant == "unevaluated":
            decision = json.dumps({**choice, "nominate": "g1"})
        response = {"id": identity, "status": "completed", "model": transport.MODEL,
                    "reasoning": request["reasoning"], "instructions": request["instructions"],
                    "tools": [], "store": False, "text": request["text"],
                    "previous_response_id": "resumed" if self.variant == "resumed" else None,
                    "usage": {"input_tokens": 7, "output_tokens": 3}, "output": [{"role": "assistant",
                    "type": "message", "content": [{"type": "output_text", "text": decision}]}]}
        if self.variant == "nested_tool":
            response["input"] = [{"additional_tools": [{"type": "function", "name": "fixture_tool"}]}]
        yield from frame({"type": "response.completed", "response": response})


class FixtureSession:
    def __init__(self, variant="ok"):
        self.variant = variant

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def post(self, url, **options):
        request = options["json"]
        packet = json.loads(request["input"][0]["content"])
        assert request == transport.request_body(packet)
        assert not transport.tool_use(request)
        assert set(request) == {"model", "reasoning", "instructions", "input", "tools", "store", "stream", "text"}
        assert len(request["input"]) == 1 and set(request["input"][0]) == {"role", "content"}
        assert set(packet["action_menu"]) == set(ACTIONS)
        assert not options["allow_redirects"] and options["stream"]
        return FixtureStream(request, self.variant)


def run(directory):
    candidates = [{"id": f"g{i}", "coordinates": g, "provenance": name} for i, (name, g) in
                  enumerate((("catalogue", GEOMETRY), ("inverse_fit", ALTERNATE)))]
    diagnostic = {"forward": {"g0": TARGET}, "residual": {"g0": [0.] * 24}, "convergence": {"g0": True}}
    blind = make_packet("linkage", TARGET, .3, 1, candidates, diagnostic, True, CONTROLLER["radii"])
    aware = make_packet("linkage", TARGET, .3, 1, candidates, diagnostic, False, CONTROLLER["radii"])
    assert {**aware, "observations": {key: value for key, value in aware["observations"].items()
                                      if key not in DIAGNOSTIC_IDS}} == blind
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        dest = Path(temp).resolve()
        request = transport.request_body(blind)
        for variant, expected in (("tool_event", "attempted_tool_use"), ("nested_tool", "attempted_tool_use"),
                                  ("resumed", "invalid_output"), ("bad_output", "invalid_output"),
                                  ("trickle", "timed_out")):
            answer = transport.exchange(FixtureSession(variant), "fixture-only", request, dest / variant,
                                        3. if variant == "trickle" else 10.)
            assert answer["audit"][expected] and answer["audit"]["decision"] is None, answer
            if variant == "trickle":
                assert answer["event_count"] > 1 and 3. <= answer["elapsed_seconds"] < 5., answer

        ledger = Ledger(dest)
        sent = []
        def policy(packet):
            sent.append(packet)
            answer = transport.exchange(FixtureSession("unevaluated" if len(sent) == 1 else "ok"),
                                        "fixture-only", transport.request_body(packet), dest / f"decision{len(sent)}", 10.)
            assert answer["audit"]["decision"] is not None and answer["audit"]["cached_input_tokens"] is None
            return {**answer["audit"], "meter": {"model_calls": 1, "input_tokens": answer["audit"]["input_tokens"],
                    "output_tokens": answer["audit"]["output_tokens"], "fees_usd": 0}}

        decisions, handoffs = trajectory("linkage", TARGET, [("catalogue", GEOMETRY), ("inverse_fit", ALTERNATE)],
            (.3, 1.), CONTROLLER, policy, linkage.forward, lambda g: linkage.check(g, TARGET), ledger, {}, blind=True)
        assert len(sent) == 2 and [p["public_checkpoint_cap"] for p in sent] == [.3, 1.]
        assert decisions[0]["failure"] == "invalid_output" and handoffs[0]["status"] == "no_nomination"
        assert decisions[1]["failure"] is None and handoffs[1]["status"] == "verified_pass"
        assert handoffs[1]["geometry_hash"] == digest(GEOMETRY)
        assert sum(event.get("model_calls", 0) for event in ledger.events) == 2
        assert sum(event.get("input_tokens", 0) for event in ledger.events) == 14
        assert handoffs[1]["deployment_minutes"] == ledger.cost(handoffs[1]["event_ids"])
    return {"passed": True, "one_packet_and_common_schema": True, "no_credentialed_calls": True,
            "nested_tool_declarations_rejected": True, "resumed_context_rejected": True,
            "malformed_output_rejected": True, "trickling_stream_deadline": True,
            "privately_ineligible_nomination": True, "charged_issued_failures": True,
            "scored_outcomes": [r["status"] for r in handoffs]}
