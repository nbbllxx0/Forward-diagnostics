"""Hess–Smith source panels with one uniform vortex strength for search."""
import numpy as np
from scipy.linalg import solve

from .geometry import cst


def surface(geometry, panels):
    x = (1 - np.cos(np.linspace(0, np.pi, panels // 2 + 1))) / 2
    upper, lower = cst(x, geometry)
    return np.column_stack((np.r_[x[::-1], x[1:]], np.r_[upper[::-1], lower[1:]]))


def hess_smith(vertices, incidence):
    edges = np.diff(vertices, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    tangent = edges / lengths[:, None]
    normal = tangent[:, [1, 0]] * [1, -1]
    midpoints = (vertices[1:] + vertices[:-1]) / 2
    delta = midpoints[:, None] - vertices[None, :-1]
    along = np.einsum("ijk,jk->ij", delta, tangent)
    outward = np.einsum("ijk,jk->ij", delta, normal)
    r1 = along**2 + outward**2
    r2 = (along - lengths)**2 + outward**2
    u = np.log(r1 / r2) / (4 * np.pi)
    v = np.arctan2(outward * lengths, along * (along - lengths) + outward**2) / (2 * np.pi)
    np.fill_diagonal(u, 0)
    np.fill_diagonal(v, 0.5)
    source = u[..., None] * tangent + v[..., None] * normal
    vortex = source[:, :, [1, 0]] * [-1, 1]
    vortex_sum = vortex.sum(axis=1)
    n = len(edges)
    matrix = np.empty((n + 1, n + 1))
    matrix[:n, :n] = np.einsum("ijk,ik->ij", source, normal)
    matrix[:n, n] = np.einsum("ik,ik->i", vortex_sum, normal)
    matrix[n, :n] = source[0] @ tangent[0] + source[-1] @ tangent[-1]
    matrix[n, n] = vortex_sum[0] @ tangent[0] + vortex_sum[-1] @ tangent[-1]
    alpha = np.deg2rad(incidence)
    wind = np.array([np.cos(alpha), np.sin(alpha)])
    rhs = -np.r_[normal @ wind, (tangent[0] + tangent[-1]) @ wind]
    strengths = solve(matrix, rhs)
    gamma = float(strengths[-1] * lengths.sum())
    return {"circulation": gamma, "response": [-2 * gamma],
            "equation_residual": float(np.max(np.abs(matrix @ strengths - rhs))), "panels": n}
