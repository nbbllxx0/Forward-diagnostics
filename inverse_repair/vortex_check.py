"""Independent continuous, piecewise-linear vortex sheet with a TE jump."""
import math

import numpy as np
from scipy.linalg import solve


def surface(geometry, panels):
    # Use a sine-squared surface parameter and a modest uniform blend, distinct
    # from the cosine nodes used by the forward solver.
    s = np.linspace(0, 1, panels // 2 + 1)
    x = 0.98 * np.sin(np.pi * s / 2)**2 + 0.02 * s**2
    basis = np.array([math.comb(3, k) * x**k * (1 - x)**(3 - k) for k in range(4)])
    camber, half = np.reshape(geometry, (2, 4)) @ basis
    shape = np.sqrt(x) * (1 - x)
    return np.column_stack((np.r_[x[::-1], x[1:]],
                            np.r_[(shape * (camber + half))[::-1], (shape * (camber - half))[1:]]))


def linear_vortex(vertices, incidence):
    z = vertices[:, 0] + 1j * vertices[:, 1]
    edges = np.diff(z)
    length = abs(edges)
    tangent = edges / length
    collocation = (z[1:] + z[:-1]) / 2
    local = (collocation[:, None] - z[None, :-1]) / tangent
    x, y = local.real, local.imag

    # Exact local integrals of the kernel and its first moment. The normal
    # velocity uses the principal value for self influence.
    straight = np.log(abs(local) / abs(local - length))
    angle = np.arctan2(y * length, x * (x - length) + y**2)
    np.fill_diagonal(straight, 0)
    np.fill_diagonal(angle, 0)
    kernel = straight + 1j * angle
    moment = (np.conj(local) * kernel - length) / length
    normal_projection = tangent[None, :] / tangent[:, None]
    start = ((kernel - moment) * normal_projection).real / (2 * np.pi)
    end = (moment * normal_projection).real / (2 * np.pi)

    n = len(edges)
    matrix = np.zeros((n + 1, n + 1))
    matrix[:n, :n] = start
    matrix[:n, 1:] += end
    matrix[n, [0, n]] = 1
    wind = np.exp(1j * np.deg2rad(incidence))
    rhs = np.r_[-(wind / tangent).imag, 0]
    sheet = solve(matrix, rhs)
    gamma = float(length @ (sheet[:-1] + sheet[1:]) / 2)
    return {"circulation": gamma, "response": [-2 * gamma],
            "equation_residual": float(np.max(np.abs(matrix @ sheet - rhs))), "panels": n}
