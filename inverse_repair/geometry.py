"""Registered geometry domains and exact dimensionless admissibility checks."""
from functools import lru_cache

import numpy as np
from numpy.polynomial import Polynomial


TASKS = ("airfoil", "cell", "linkage")
BOUNDS = {
    "airfoil": ([-0.06] * 4 + [0.10] * 4, [0.12] * 4 + [0.25] * 4),
    "cell": ([0.035] * 4, [0.12] * 4),
    "linkage": ([0.10, 0.70, 0.55, 0.25, -0.35], [0.24, 1.10, 0.95, 0.75, 0.35]),
}
NAMES = {
    "airfoil": ["m0", "m1", "m2", "m3", "t0", "t1", "t2", "t3"],
    "cell": ["horizontal", "vertical", "ascending", "descending"],
    "linkage": ["crank", "coupler", "rocker", "point_fraction", "point_offset"],
}
RULES = {
    "airfoil": {"unit": "chord length (1 m)", "coefficient_units": "dimensionless",
                "shape": "sqrt(x)(1-x) times cubic Bernstein camber plus or minus half-thickness",
                "interior_thickness": "strictly positive", "thickness_chord": [0.09, 0.16],
                "incidence_degrees": 3, "flow": "two-dimensional incompressible inviscid potential flow with Kutta condition",
                "applicability": "attached-flow model at the specified incidence",
                "load": "dimensionless sectional CL", "lift_tolerance": 0.02},
    "cell": {"unit": "unit-square side length", "width_units": "unit-square side lengths",
             "shape": "union of periodic centered strips at 0, 90, 45 and -45 degrees",
             "solid_fraction_max": 0.50,
             "material": "isotropic linear elastic plane stress", "base_E": 1, "poisson": 0.30,
             "load": ["Ex/E", "Ey/E", "Gxy/E"], "property_tolerance": 0.01},
    "linkage": {"unit": "ground-pivot distance", "branch": "positive oriented cross product",
                "coordinate_units": ["ground lengths", "ground lengths", "ground lengths",
                                     "coupler length fraction", "ground lengths"],
                "offset_direction": "positive is counterclockwise from the coupler axis by 90 degrees",
                "index_angles_degrees": list(range(0, 360, 30)), "path_tolerance": 0.015,
                "full_cycle": True, "transmission_angle_degrees": [25, 155]},
}
x_poly = Polynomial([0, 1])
BERNSTEIN = tuple(k * x_poly**i * (1 - x_poly)**(3-i) for i, k in enumerate((1, 3, 3, 1)))


def cst(x, geometry):
    m, t = np.split(np.asarray(geometry), 2)
    basis = np.column_stack([poly(x) for poly in BERNSTEIN])
    scale = np.sqrt(x) * (1 - x)
    return scale * (basis @ (m + t)), scale * (basis @ (m - t))


def thickness(geometry):
    p = sum(t * b for t, b in zip(geometry[4:], BERNSTEIN))
    numerator = (1 - 3 * x_poly) * p + 2 * x_poly * (1 - x_poly) * p.deriv()
    x = [float(q.real) for q in numerator.roots() if abs(q.imag) < 1e-8 and 0 < q.real < 1]
    return max(2 * np.sqrt(t) * (1 - t) * p(t) for t in x)


NORMALS = np.array([[0, 1], [1, 0], [-1, 1], [1, 1]])
OFFSETS = (0.5, 0.5, 0.0, 0.0)
NORMAL_LENGTHS = np.linalg.norm(NORMALS, axis=1)


def strip_membership(points, widths):
    coordinates = np.asarray(points) @ NORMALS.T - OFFSETS
    distance = abs(coordinates - np.rint(coordinates)) / NORMAL_LENGTHS
    return np.any(distance <= 0.5 * np.asarray(widths), axis=-1)


def strip_lines(widths):
    lines = []
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    for normal, offset, width in zip(NORMALS, OFFSETS, np.asarray(widths) * NORMAL_LENGTHS):
        limits = corners @ normal
        for winding in (-1, 0, 1, 2):
            for side in (-1, 1):
                shift = offset + winding + side * width / 2
                if limits.min() < shift < limits.max():
                    lines.append((normal, shift))
    return lines


def split_polygon(polygon, normal, shift):
    values = polygon @ normal - shift
    if min(values) >= -1e-12 or max(values) <= 1e-12:
        return (polygon,)
    left, right = [], []
    for i, vertex in enumerate(polygon):
        value = values[i]
        if value <= 1e-12:
            left.append(vertex)
        if value >= -1e-12:
            right.append(vertex)
        j = (i + 1) % len(polygon)
        if value * values[j] < -1e-24:
            cross = vertex + value / (value - values[j]) * (polygon[j] - vertex)
            left.append(cross)
            right.append(cross)
    return tuple(np.array(side) for side in (left, right))


def polygon_area(poly):
    x, y = poly.T
    return float((x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def cut_square(x, y, h, lines):
    polygons = [np.array([[x, y], [x + h, y], [x + h, y + h], [x, y + h]])]
    for normal, shift in lines:
        polygons = [part for poly in polygons for part in split_polygon(poly, normal, shift)]
    return polygons


@lru_cache(maxsize=2048)
def solid_area(widths):
    return sum(polygon_area(p) for p in cut_square(0., 0., 1., strip_lines(widths))
               if strip_membership(p.mean(axis=0), widths))


def box_ok(task, geometry):
    lo, hi = map(np.asarray, BOUNDS[task])
    g = np.asarray(geometry)
    return g.shape == lo.shape and np.isfinite(g).all() and bool(np.all((lo <= g) & (g <= hi)))


def geometry_ok(task, geometry):
    if not box_ok(task, geometry):
        return False
    if task == "airfoil":
        return 0.09 <= thickness(geometry) <= 0.16
    if task == "cell":
        return solid_area(tuple(geometry)) <= 0.50
    return True


def family(task, g):
    if task == "linkage":
        return ("low" if g[0] <= 0.13 else "high" if g[0] >= 0.21
                else "development" if 0.14 <= g[0] <= 0.20 else None)
    contrast = g[0] - g[3] if task == "airfoil" else sum(g[:2]) - sum(g[2:])
    return "positive" if contrast >= 0.06 else "negative" if contrast <= -0.06 else (
        "development" if abs(contrast) <= 0.03 else None)
