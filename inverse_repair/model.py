"""Versioned subscription CLI instructions and output schemas."""
from .packet import ACTIONS, output

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "nominate": {"type": ["string", "null"]},
        "evidence": {"type": ["string", "null"]},
    },
    "required": ["action", "nominate", "evidence"],
    "additionalProperties": False,
}
RECIPE_SCHEMA = {
    "type": "object",
    "properties": {
        "degree": {"type": "integer", "enum": [1, 2]},
        "ridge_penalty": {"type": "number", "exclusiveMinimum": 0, "maximum": 10},
        "standardize": {"type": "boolean"},
        "fit_intercept": {"type": "boolean"},
    },
    "required": ["degree", "ridge_penalty", "standardize", "fit_intercept"],
    "additionalProperties": False,
}
INSTRUCTIONS = (
    "Choose one action from the fixed engineering menu. Before the action executes, "
    "nominate a previously forward-evaluated candidate by local ID, use action_result "
    "for the designated output of the selected action, or use null for no handoff. "
    "Use one visible observation ID as evidence or use null. Return only the fixed JSON response. "
    "The harness executes the action and resolves the nomination. Use only the engineering packet."
)
RECIPE = (
    "Choose one task-conditioned CPU ridge-regression recipe for forward response. "
    "Fit one head per task with the same recipe on up to 48 development labels per task. "
    "Use normalized geometry coordinates and degree 1 or 2 polynomial features. "
    "Select degree, standardization, fit intercept and a ridge penalty in (0, 10]. "
    "Predict sectional lift at 3 degrees for cubic CST airfoils, Ex/E, Ey/E and Gxy/E "
    "for periodic strip cells, and indexed path coordinates for four-bar linkages. "
    "Return only the fixed JSON response."
)


def validate(value, label, packet):
    if label != "recipe":
        # The timing packet has exactly one prior evaluated candidate: g0.
        return output(value, ("g0",)) is not None
    return (isinstance(value, dict) and set(value) == set(RECIPE_SCHEMA["required"])
            and type(value["degree"]) is int and value["degree"] in (1, 2)
            and type(value["ridge_penalty"]) in (int, float) and 0 < value["ridge_penalty"] <= 10
            and type(value["standardize"]) is bool and type(value["fit_intercept"]) is bool)
