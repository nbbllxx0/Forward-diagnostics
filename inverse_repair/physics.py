"""Separation between search evaluation and committed-geometry verification."""
import numpy as np
from scipy.linalg import LinAlgWarning
import warnings

from . import airfoil, linkage, panel, vortex_check
from .cell_check import assemble
from .cell_forward import raster
from .geometry import geometry_ok


class Physics:
    def __init__(self, settings, directory):
        self.settings = settings
        self.directory = directory
        self.sequence = 0

    def _airfoil(self, geometry, nested):
        settings = self.settings["airfoil"]
        meshes = settings["checker_panels"] if nested else [settings["forward_panels"]]
        surface, solver = (vortex_check.surface, vortex_check.linear_vortex) if nested else (panel.surface, panel.hess_smith)
        levels = []
        for resolution in meshes:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", LinAlgWarning)
                    result = solver(surface(geometry, resolution), settings["incidence"])
                converged = (result["equation_residual"] <= settings["equation_residual_limit"]
                             and bool(np.isfinite(result["response"]).all()))
                levels.append({**result, "converged": converged, "operable": converged})
            except (ValueError, np.linalg.LinAlgError, LinAlgWarning) as error:
                levels.append({"response": None, "converged": False, "operable": False,
                               "panels": resolution, "reason": type(error).__name__})
        return levels, len(levels)

    def forward(self, task, geometry):
        if not geometry_ok(task, geometry):
            return {"response": None, "converged": False, "operable": False, "reason": "invalid_geometry",
                    "mechanics_solves": 0}
        if task == "linkage":
            return {**linkage.forward(geometry), "mechanics_solves": 1}
        if task == "cell":
            settings = self.settings["cell"]
            return {**raster(geometry, settings["raster_resolution"], settings["poisson"]), "mechanics_solves": 1}
        levels, work = self._airfoil(geometry, False)
        return {**levels[0], "levels": levels, "mechanics_solves": work}

    def independent(self, task, geometry):
        if not geometry_ok(task, geometry):
            return {"status": "invalid_geometry", "mechanics_solves": 0}
        if task == "linkage":
            return {**linkage.independent(geometry), "mechanics_solves": 1}
        if task == "cell":
            settings = self.settings["cell"]
            levels = []
            for resolution in settings["checker_resolutions"]:
                try:
                    levels.append(assemble(geometry, resolution, settings["poisson"]))
                except (ValueError, RuntimeError) as err:
                    levels.append({"converged": False, "reason": str(err), "resolution": resolution})
            work = len(levels)
        else:
            levels, work = self._airfoil(geometry, True)
        result = {"status": "unresolved_verification", "levels": levels, "mechanics_solves": work}
        if all(level.get("converged") for level in levels):
            if task == "airfoil":
                result["CL_resolution_difference"] = abs(levels[-1]["response"][0] - levels[0]["response"][0])
                if result["CL_resolution_difference"] > self.settings["airfoil"]["checker_CL_resolution_limit"]:
                    result["reason"] = "lift_discretization_not_converged"
                    return result
            result.update(status="solved", response=levels[-1]["response"])
        return result

    def verify(self, task, geometry, target):
        if task == "linkage":
            return {**linkage.check(geometry, target), "mechanics_solves": int(geometry_ok(task, geometry))}
        result = self.independent(task, geometry)
        if result["status"] == "solved":
            medium, fine = [level["response"] for level in result["levels"]]
            tolerance = [0.02] if task == "airfoil" else [0.01] * 3
            result.update(airfoil.guard_status(fine, medium, target, tolerance))
        return result
