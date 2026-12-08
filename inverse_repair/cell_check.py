"""Boundary-fitted periodic triangles and independent equilibrium checks."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .geometry import cut_square, strip_membership, strip_lines, solid_area


def triangles(widths, n, homogeneous):
    lines = [] if homogeneous else strip_lines(widths)
    triangles = []
    for i, j in np.ndindex(n, n):
        polygons = cut_square(i/n, j/n, 1/n, lines)
        for boundary in polygons:
            center = boundary.mean(axis=0)
            if homogeneous or strip_membership(center, widths):
                triangles.extend(np.stack([center, p, q]) for p, q in zip(boundary, np.roll(boundary, -1, axis=0)))
    return np.asarray(triangles)


def assemble(widths, n, nu, homogeneous=False):
    elements = triangles(widths, n, homogeneous)
    xy = np.round(np.remainder(np.round(elements, 12), 1.), 12)
    _, node = np.unique(xy.reshape(-1, 2), axis=0, return_inverse=True)
    dofs = (2 * node.reshape(-1, 3, 1) + [0, 1]).reshape(-1, 6)
    x, y = elements.transpose(2, 0, 1)
    dx = np.roll(y, -1, axis=1) - np.roll(y, 1, axis=1)
    dy = np.roll(x, 1, axis=1) - np.roll(x, -1, axis=1)
    jac = (x * dx).sum(axis=1)
    if not np.all(jac > 1e-20):
        raise ValueError("triangle orientation or degeneracy")
    weights = jac / 2
    area = weights.sum()
    expected_area = 1. if homogeneous else solid_area(tuple(widths))
    if abs(area - expected_area) > 1e-9:
        raise ValueError("triangle sum disagrees with clipped solid area")

    strain = np.zeros((len(elements), 3, 6))
    dx, dy = dx / jac[:, None], dy / jac[:, None]
    strain[:, 0, 0::2], strain[:, 1, 1::2] = dx, dy
    strain[:, 2, 0::2], strain[:, 2, 1::2] = dy, dx
    d = np.diag([1. / (1. - nu**2)] * 2 + [0.5 / (1. + nu)])
    d[0, 1] = d[1, 0] = nu * d[0, 0]
    stress = d @ strain
    local_k = weights[:, None, None] * (strain.transpose(0, 2, 1) @ stress)
    size = int(dofs.max()) + 1
    rows = np.repeat(dofs, 6, axis=1).ravel()
    cols = np.tile(dofs, (1, 6)).ravel()
    matrix = coo_matrix((local_k.ravel(), (rows, cols)), shape=(size, size)).tocsc()
    loads = np.zeros((size, 3))
    np.add.at(loads, dofs, weights[:, None, None] * stress.transpose(0, 2, 1))
    # Periodic fluctuations share DOFs across opposite edges. Gauge-fix one solid node.
    reduced = matrix[2:, 2:]
    field = np.zeros_like(loads)
    field[2:] = splu(reduced).solve(-loads[2:])
    residual = float(np.linalg.norm(matrix @ field + loads) / (1 + np.linalg.norm(loads)))
    total_strain = np.eye(3)[None] + strain @ field[dofs]
    effective = np.einsum("i,ija->ja", weights, d @ total_strain)
    reciprocity = float(np.max(abs(effective - effective.T)))
    compliance = np.linalg.inv(effective)
    converged = residual < 1e-8 and reciprocity < 1e-8 and np.min(np.linalg.eigvalsh(effective)) > 0
    return {"response": (1. / np.diag(compliance)).tolist(), "converged": bool(converged),
            "residual": residual, "reciprocity_error": reciprocity, "area": float(area),
            "triangles": len(elements)}
