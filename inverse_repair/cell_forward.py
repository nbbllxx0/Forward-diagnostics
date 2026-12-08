"""Periodic raster continuum homogenization with bilinear square elements."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .geometry import strip_membership


def material(nu):
    return np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)


def moduli(stiffness):
    compliance = np.linalg.inv(stiffness)
    return (1.0 / np.diag(compliance)).tolist()


def raster(widths, n, nu, homogeneous=False):
    points = (np.indices((n, n)).reshape(2, -1).T + 0.5) / n
    solid = np.ones(len(points), dtype=bool) if homogeneous else strip_membership(points, widths)
    density = np.where(solid, 1., 1e-7)
    p = np.indices((n, n)).reshape(2, -1).T
    offsets = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    vertices = (p[:, None] + offsets) % n
    index = vertices[..., 0] * n + vertices[..., 1]
    dof = (2 * index[..., None] + [0, 1]).reshape(-1, 8)

    elastic = material(nu)
    local_k, local_f = np.zeros((8, 8)), np.zeros((8, 3))
    xi, eta = (2 * offsets - 1).T
    gauss = 1 / np.sqrt(3)
    for x in (-gauss, gauss):
        for y in (-gauss, gauss):
            dx = xi * (1 + eta * y) * n / 2
            dy = eta * (1 + xi * x) * n / 2
            b = np.zeros((3, 8))
            b[0, 0::2], b[1, 1::2], b[2, 0::2], b[2, 1::2] = dx, dy, dy, dx
            local_k += b.T @ elastic @ b / (4*n*n)
            local_f += b.T @ elastic / (4*n*n)

    size = 2 * n * n
    k = coo_matrix(((density[:, None, None] * local_k).ravel(),
                    (np.broadcast_to(dof[:, :, None], (n*n, 8, 8)).ravel(),
                     np.broadcast_to(dof[:, None, :], (n*n, 8, 8)).ravel())),
                   shape=(size, size)).tocsr()
    f = np.zeros((size, 3))
    np.add.at(f, dof, density[:, None, None] * local_f)
    displacement = spsolve(k[2:, 2:], -f[2:])
    residual = float(np.linalg.norm(k[2:, 2:] @ displacement + f[2:]) / (1 + np.linalg.norm(f)))
    stiffness = density.mean() * elastic + f[2:].T @ displacement
    return {"response": moduli(stiffness), "converged": bool(residual < 1e-8),
            "residual": residual, "raster_fraction": float(solid.mean())}
