"""Four-bar forward path and independent vector-loop verifier."""
import numpy as np

from .geometry import RULES, geometry_ok


ANGLES = np.deg2rad(RULES["linkage"]["index_angles_degrees"])


def forward(geometry):
    a, b, c, fraction, offset = geometry
    theta = np.r_[ANGLES, np.linspace(0, 2 * np.pi, 181)]
    crank = a * np.column_stack((np.cos(theta), np.sin(theta)))
    line = np.array([1., 0.]) - crank
    distance = np.linalg.norm(line, axis=1)
    if np.any(distance >= b + c) or np.any(distance <= abs(b - c)):
        return {"response": None, "converged": True, "operable": False, "reason": "closure"}
    direction = line / distance[:, None]
    projected = (b * b - c * c + distance**2) / (2 * distance)
    height = np.sqrt(np.maximum(0, b * b - projected**2))
    perp = np.column_stack((-direction[:, 1], direction[:, 0]))
    segment = projected[:, None] * direction + height[:, None] * perp
    point = crank + fraction * segment + (offset / b) * np.column_stack((-segment[:, 1], segment[:, 0]))
    tau = np.rad2deg(np.arccos(np.clip((b*b + c*c - distance**2) / (2*b*c), -1, 1)))
    return {"response": point[:len(ANGLES)].ravel().tolist(), "converged": True,
            "operable": bool(np.min(tau) >= 25 and np.max(tau) <= 155),
            "transmission_angles": [float(tau.min()), float(tau.max())]}


def cycle(a, b, c):
    extrema = np.array([1.0 - a, 1.0 + a])
    if extrema[0] <= abs(b - c) or extrema[1] >= b + c:
        return {"status": "property_or_path_failure", "reason": "full_cycle_closure"}
    transmission = np.rad2deg(np.arccos(np.clip((b*b + c*c - extrema**2) / (2*b*c), -1, 1)))
    if transmission[0] < 25 or transmission[1] > 155:
        return {"status": "property_or_path_failure", "reason": "full_cycle_transmission",
                "transmission_angles": transmission.tolist()}
    return {"status": "solved", "transmission_angles": transmission.tolist()}


def independent(geometry):
    if not geometry_ok("linkage", geometry):
        return {"status": "invalid_geometry"}
    a, b, c, fraction, offset = geometry
    operability = cycle(a, b, c)
    if operability["status"] != "solved":
        return operability

    crank = a * np.exp(1j * ANGLES)
    separation = 1 - crank
    cosine = (b*b - c*c - abs(separation)**2) / (2*c*abs(separation))
    rocker_phase = np.angle(separation) + np.arccos(np.clip(cosine, -1, 1))
    coupler = 1 + c * np.exp(1j * rocker_phase) - crank
    closure_error = float(np.max(abs(abs(coupler) - b)))
    if closure_error > 1e-11:
        return {"status": "unresolved_verification", "reason": "loop_residual", "residual": closure_error}
    point = crank + (fraction + 1j * offset / b) * coupler
    return {"status": "solved", "response": np.column_stack((point.real, point.imag)).ravel().tolist(),
            "transmission_angles": operability["transmission_angles"], "loop_residual": closure_error}


def check(geometry, target):
    result = independent(geometry)
    if result["status"] == "solved":
        error = np.linalg.norm((np.asarray(result["response"]) - target).reshape(-1, 2), axis=1)
        result["maximum_error"] = float(max(error))
        result["status"] = "verified_pass" if max(error) <= 0.015 else "property_or_path_failure"
    return result
