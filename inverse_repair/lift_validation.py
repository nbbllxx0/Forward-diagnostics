"""Development-only analytic and guarded-acceptance fixtures."""
import numpy as np

from . import panel, vortex_check
from .airfoil import guard_status


def symmetric_naca(panels):
    x = np.sin(np.linspace(0, np.pi / 2, panels // 2 + 1))**2
    half = 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                  + 0.2843 * x**3 - 0.1036 * x**4)
    half[-1] = 0
    return np.column_stack((np.r_[x[::-1], x[1:]], np.r_[half[::-1], -half[1:]]))


def joukowski(panels, independent):
    offset, radius = 0.08, 1.08
    fraction = np.linspace(0, 1, panels + 1)
    if independent:
        fraction = fraction - 0.25 * np.sin(2 * np.pi * fraction) / (2 * np.pi)
    circle = -offset + radius * np.exp(2j * np.pi * fraction)
    mapped = circle + 1 / circle
    chord = 3 + 2 * offset + 1 / (1 + 2 * offset)
    return np.column_stack(((mapped.real - (2 - chord)) / chord, mapped.imag / chord)), chord, radius


def references(settings, ledger):
    forward_n = settings["forward_panels"]
    levels = [forward_n, *settings["checker_panels"]]
    results = {}
    for name, incidence in (("naca0012", 0), ("joukowski", 3)):
        results[name] = {}
        for solver_name, solver in (("hess_smith", panel.hess_smith), ("linear_vortex", vortex_check.linear_vortex)):
            rows = []
            for n in levels:
                if name == "naca0012":
                    vertices, exact_gamma = symmetric_naca(n), 0.0
                else:
                    vertices, chord, radius = joukowski(n, solver_name == "linear_vortex")
                    exact_gamma = -4 * np.pi * radius * np.sin(np.deg2rad(incidence)) / chord
                val, event = ledger.measure("airfoil_reference", solver_name,
                    lambda: {**solver(vertices, incidence), "mechanics_solves": 1}, {"task": "airfoil"})
                rows.append({**val, "event_id": event["event_id"], "incidence_degrees": incidence,
                             "exact_circulation": exact_gamma, "exact_CL": -2 * exact_gamma,
                             "CL_error": abs(val["response"][0] + 2 * exact_gamma),
                             "circulation_error": abs(val["circulation"] - exact_gamma)})
            limit = settings["reference_forward_error"] if solver_name == "hess_smith" else settings["reference_checker_error"]
            used_error = rows[0 if solver_name == "hess_smith" else -1]["CL_error"]
            converges = (all(row["CL_error"] < settings["reference_checker_error"] for row in rows)
                         or rows[0]["CL_error"] > rows[1]["CL_error"] > rows[2]["CL_error"])
            results[name][solver_name] = {"levels": rows, "pass": used_error <= limit and converges
                and max(row["equation_residual"] for row in rows) <= settings["equation_residual_limit"]}
    boundary = []
    for edge in (-1, 1):
        for label, offset in (("inside", -1e-7), ("at", 0), ("outside", 1e-7)):
            fine, coarse = edge * 0.01, edge * (-offset)
            checked = guard_status([fine], [coarse], [0.0], [0.02])
            expected = "unresolved_verification" if label == "outside" else "verified_pass"
            assert checked["status"] == expected
            boundary.append({"case": label, "direction": edge, "target": [0.0],
                             "guarded_error": checked["error"][0] + checked["discretization_guard"][0], **checked})
    return {"references": results, "boundary": boundary,
            "pass": all(result["pass"] for case in results.values() for result in case.values())}
