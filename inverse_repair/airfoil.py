"""CST airfoil meshes, cold-start forward solve and independent guards."""
import re
import time
from pathlib import Path

import numpy as np

from .geometry import cst, geometry_ok
from .su2 import solve


def write_mesh(path, geometry, counts, farfield, independent):
    n, levels = counts
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # The verification grid redistributes both the wall nodes and wall-normal layers.
    wall_angle = angle + (0.12 * np.sin(angle) if independent else 0)
    x = (1 + np.cos(wall_angle)) / 2
    upper, lower = cst(x, geometry)
    wall = np.column_stack((x, np.where(angle < np.pi, upper, lower)))
    outer = np.array([0.5, 0.0]) + farfield * np.column_stack((np.cos(wall_angle), np.sin(wall_angle)))
    first = (0.000008 if n <= 192 else 0.000004) if independent else 0.000014
    fraction = np.r_[0., np.geomspace(first / farfield, 1., levels)]
    grid = wall[None] + fraction[:, None, None] * (outer - wall)[None]
    inner, outer = grid[:-1], grid[1:]
    radial = outer - inner
    tangent = np.roll(inner, -1, axis=1) - inner
    outer_tangent = np.roll(outer, -1, axis=1) - outer
    for vector in (radial, np.roll(radial, -1, axis=1)):
        for edge in (tangent, outer_tangent):
            if np.any(vector[..., 0] * edge[..., 1] - vector[..., 1] * edge[..., 0] <= 0):
                raise ValueError("nonpositive quadrilateral Jacobian")

    with path.open("w", encoding="ascii") as file:
        file.write(f"NDIME= 2\nNELEM= {n * levels}\n")
        for j in range(levels):
            file.writelines(f"9 {j*n+i} {(j+1)*n+i} {(j+1)*n+(i+1)%n} {j*n+(i+1)%n}\n"
                            for i in range(n))
        file.write(f"NPOIN= {n * (levels+1)}\n")
        file.writelines(f"{px:.15g} {py:.15g} {i}\n" for i, (px, py) in enumerate(grid.reshape(-1, 2)))
        file.write("NMARK= 2\n")
        for tag, base in (("airfoil", 0), ("farfield", n*levels)):
            file.write(f"MARKER_TAG= {tag}\nMARKER_ELEMS= {n}\n")
            file.writelines(f"3 {base+i} {base+(i+1)%n}\n" for i in range(n))


def resolve(geometry, settings, directory, meshes):
    root = Path(settings["su2"])
    kind = "checker" if len(meshes) == 2 else "forward"
    directory.mkdir(parents=True, exist_ok=False)
    results = []
    for i, mesh_counts in enumerate(meshes):
        start = time.perf_counter()
        mesh = directory / f"mesh{i}.su2"
        try:
            write_mesh(mesh, geometry, mesh_counts, settings["farfield_chords"], kind == "checker")
        except ValueError as err:
            results.append({"converged": False, "reason": str(err), "mesh_seconds": time.perf_counter() - start})
            continue
        elapsed = time.perf_counter() - start
        result = solve(root, directory / f"level{i}", mesh, settings["incidence"],
                       settings[f"{kind}_iterations"], settings[f"{kind}_timeout_seconds"], kind)
        results.append({**result, "mesh_seconds": elapsed, "mesh_counts": mesh_counts})
    return results


def load_zones(path):
    data, angle = {}, None
    for line in path.read_text().splitlines():
        match = re.search(r"alpha=(\d+)", line)
        if match:
            angle = int(match[1])
            data.setdefault(angle, [])
        elif angle is not None and line.strip() and line.lstrip()[0] in "0123456789-+":
            data[angle].append([float(value) for value in line.split()])
    return {k: np.asarray(v) for k, v in data.items()}


def load_surface(path):
    """Read the named point fields from SU2's legacy ASCII surface VTK export."""
    source = path.read_text(encoding="ascii")
    # Values can contain 'e' in scientific notation, so use explicit block delimiters.
    point = re.search(r"(?ms)^POINTS (\d+) \w+\s*\n(.*?)^CELLS", source)
    scalar = re.search(r"(?ms)^SCALARS Pressure_Coefficient \w+ 1\s*\nLOOKUP_TABLE \w+\s*\n(.*?)^(?:SCALARS|VECTORS)", source)
    vector = re.search(r"(?ms)^VECTORS Skin_Friction_Coefficient \w+\s*\n(.*?)^(?:SCALARS|VECTORS)", source)
    if not all((point, scalar, vector)):
        raise ValueError("Pressure and skin-friction point fields were not written.")
    n = int(point[1])
    xyz = np.fromstring(point[2], sep=" ").reshape(n, 3)
    cp = np.fromstring(scalar[1], sep=" ")
    cf = np.linalg.norm(np.fromstring(vector[1], sep=" ").reshape(n, 3), axis=1)
    if len(cp) != n or not all(np.isfinite(x).all() for x in (xyz, cp, cf)):
        raise ValueError("Surface output has missing or nonfinite values.")
    return xyz, cp, cf


def validation_comparison(run, angle, thresholds, ref=Path("reference")):
    validation = {"pass": False}
    try:
        points, cp, cf = load_surface(run / "surface_flow.vtk")
        sample = np.linspace(0.01, 0.98, 120)
        errors = {}
        for name, field_values in (("cp", cp), ("cf", cf)):
            reference = load_zones(ref / f"n0012{name}_cfl3d_sa.dat")[angle]
            split = np.argmin(reference[:, 0])
            surfaces = [(points[:, 1] > 0, reference if name == "cf" else reference[:split+1])]
            if name == "cp":
                surfaces.append((points[:, 1] < 0, reference[split:]))
            for index, (mask, expected) in enumerate(surfaces):
                x = points[mask, 0]
                order = np.argsort(x)
                reference_order = np.argsort(expected[:, 0])
                prediction = np.interp(sample, x[order], field_values[mask][order])
                expected = np.interp(sample, expected[reference_order, 0], expected[reference_order, 1])
                errors[f"{name}_{index}_rms"] = float(np.sqrt(np.mean((prediction - expected)**2)))
        forces = np.loadtxt(ref / "n0012clcd_cfl3d_sa.dat", skiprows=4)
        expected_forces = forces[forces[:, 0] == angle, 1:][0]
        curves_ok = all(value <= thresholds["reference_cp_rms" if key.startswith("cp") else "reference_cf_rms"]
                        for key, value in errors.items())
        return {"pass": curves_ok, **errors, "CFL3D_force": expected_forces.tolist()}
    except (OSError, KeyError, ValueError, IndexError) as err:
        return {**validation, "reason": str(err)}


def guard_status(fine, medium, target, tolerance, upper_only=()):
    fine, medium, target, tolerance = (np.asarray(x) for x in (fine, medium, target, tolerance))
    error = abs(fine - target)
    if upper_only:
        error[list(upper_only)] = (fine - target)[list(upper_only)]
    guard = abs(fine - medium)
    if np.all(error + guard <= tolerance):
        status = "verified_pass"
    elif np.any(error - guard > tolerance):
        status = "property_or_path_failure"
    else:
        status = "unresolved_verification"
    return {"status": status, "fine": fine.tolist(), "medium": medium.tolist(), "error": error.tolist(),
            "discretization_guard": guard.tolist()}
