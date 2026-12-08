"""Launch and meter one cold-start incompressible SU2 solve."""
import csv
import ctypes
import math
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np


def settings_from_template(template, replacements):
    lines = [line for line in template.read_text().splitlines()
             if line.split("=", 1)[0].strip() not in replacements]
    lines.extend(f"{key}= {value}" for key, value in replacements.items())
    return "\n".join(lines) + "\n"


def child_cpu(process):
    if os.name != "nt":
        return None
    clocks = [ctypes.c_uint64() for _ in range(4)]
    function = ctypes.windll.kernel32.GetProcessTimes
    if function(ctypes.c_void_p(int(process._handle)), *(ctypes.byref(t) for t in clocks)):
        return (clocks[2].value + clocks[3].value) / 1e7
    return None


def csv_columns(path):
    with path.open(newline="") as source:
        rows = list(csv.reader(source, skipinitialspace=True))
    keys = [k.strip().strip('"') for k in rows[0]]
    array = np.asarray(rows[1:], dtype=float).reshape(-1, len(keys))
    return dict(zip(keys, array.T))


def solve(root, directory, mesh, angle, iterations, timeout, accuracy):
    directory.mkdir(parents=True, exist_ok=False)
    directory = directory.resolve()
    density, viscosity = 2.13163, 1.853e-5
    speed = 6_000_000 * viscosity / density
    a = math.radians(angle)
    config = {
        "MESH_FILENAME": Path(os.path.relpath(mesh.resolve(), directory)).as_posix(),
        "INC_VELOCITY_INIT": f"({speed * math.cos(a):.16g}, {speed * math.sin(a):.16g}, 0)",
        "AOA": str(angle), "ITER": str(iterations), "RESTART_SOL": "NO",
        "HISTORY_OUTPUT": "(ITER, RMS_RES, AERO_COEFF)",
        "VOLUME_OUTPUT": "(COORDINATES, SOLUTION, PRIMITIVE)",
        "OUTPUT_FILES": "(SURFACE_PARAVIEW_ASCII)" if accuracy == "reference" else "NONE",
        "OUTPUT_WRT_FREQ": str(iterations + 1),
        "CONV_RESIDUAL_MINVAL": "-13",
    }
    if accuracy != "reference":
        config.update(CFL_NUMBER="1.0", CFL_ADAPT="YES", CFL_ADAPT_PARAM="(0.5, 1.1, 0.5, 12.0)",
                      NUM_METHOD_GRAD="WEIGHTED_LEAST_SQUARES", SLOPE_LIMITER_FLOW="VENKATAKRISHNAN")
    (directory / "case.cfg").write_text(settings_from_template(
        root / "turbulent-reference" / "turb_naca0012.cfg", config), encoding="ascii")
    executable = (root / "bin" / "SU2_CFD.exe").resolve()
    start = time.perf_counter()
    with (directory / "solver.log").open("wb") as log:
        process = subprocess.Popen([str(executable), "-t", "1", "case.cfg"], cwd=directory,
                                   stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, "OMP_NUM_THREADS": "1"})
        try:
            process.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            timed_out = True
        cpu_seconds = child_cpu(process)
    result = {"wall_seconds": time.perf_counter() - start, "solver_cpu_seconds": cpu_seconds,
              "returncode": process.returncode, "timed_out": timed_out, "converged": False}
    try:
        history = csv_columns(directory / "history.csv")
        values = np.column_stack((history["CL"], history["CD"], history["rms[P]"],
                                  history["rms[nu]"]))
        result["iterations"] = len(values)
        if len(values):
            result["last"] = values[-1].tolist()
        if len(values) < 100 or not np.isfinite(values).all() or process.returncode:
            return result
        older, current = values[-100:-50], values[-50:]
        drift = abs(current.mean(axis=0) - older.mean(axis=0))[:2]
        spread = np.ptp(values[-100:, :2], axis=0)
        force_limits = np.array([0.002, 0.0001]) if accuracy == "forward" else np.array([0.0005, 0.00003])
        residual_drop = values[:10, 2:].max(axis=0) - values[-50:, 2:].max(axis=0)
        result.update(response=current[:, :2].mean(axis=0).tolist(), force_drift=drift.tolist(),
                      force_spread=spread.tolist(), residual_drop=residual_drop.tolist(),
                      converged=bool(np.all(spread <= force_limits)
                                     and np.all(residual_drop >= (2 if accuracy == "forward" else 3))))
    except (ValueError, KeyError, IndexError, OSError) as err:
        result["history_error"] = str(err)
    return result
