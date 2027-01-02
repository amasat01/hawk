"""NumPy references of the pilot's gravity kernels, written from the mathematics and not from the C++.

Vectors are arrays of shape ``(samples, 3)`` here; the kernels take them as ``(3, samples)``.
"""

import math

import numpy as np


def rotation_matrices(q: np.ndarray) -> np.ndarray:
    """The matrices of unit quaternions ``(w, x, y, z)`` (one per row), that turn body vectors into inertial ones."""
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                axis=-1,
            ),
            np.stack(
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                axis=-1,
            ),
            np.stack(
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                axis=-1,
            ),
        ],
        axis=-2,
    )


def j2_acceleration(r, mu, radius, j2):
    """The point-mass plus J2 acceleration at the relative position ``r`` (axis along z)."""
    x, y, z = r.T
    d = np.linalg.norm(r, axis=1)
    k = 1.5 * j2 * mu * radius**2 / d**5
    s2 = 5 * z * z / (d * d)
    return -mu * r / d[:, None] ** 3 - k[:, None] * np.stack(
        [x * (1 - s2), y * (1 - s2), z * (3 - s2)], axis=1
    )


def j2_gradient(r, mu, radius, j2):
    """The gravity gradient d(acceleration)/d(position) of :func:`j2_acceleration`, shape ``(samples, 3, 3)``.

    Each component is ``a_i = r_i k_i`` with ``k_i = -mu R^-3 + K c_i R^-5 - 5 K z^2 R^-7``, ``K = -3/2 J2 mu radius^2``
    and ``c = (1, 1, 3)``, so ``da_i/dr_j = delta_ij k_i + r_i dk_i/dr_j``.
    """
    z = r[:, 2]
    d = np.linalg.norm(r, axis=1)
    big_k = -1.5 * j2 * mu * radius**2
    c = np.array([1.0, 1.0, 3.0])
    k = (
        -mu * d[:, None] ** -3
        + big_k * c * d[:, None] ** -5
        - 5 * big_k * (z * z / d**7)[:, None]
    )
    slope = (
        3 * mu * d[:, None] ** -5
        - 5 * big_k * c * d[:, None] ** -7
        + 35 * big_k * (z * z / d**9)[:, None]
    )
    jac = r[:, :, None] * slope[:, :, None] * r[:, None, :]
    jac[:, :, 2] -= r * (10 * big_k * z / d**7)[:, None]
    for i in range(3):
        jac[:, i, i] += k[:, i]
    return jac


def j2_acceleration_rotated(r, q, mu, radius, j2):
    """The J2 acceleration for the body axes given by ``q``: formed in the body frame, then turned back."""
    turn = rotation_matrices(q)
    body = np.einsum("nji,nj->ni", turn, r)
    return np.einsum("nij,nj->ni", turn, j2_acceleration(body, mu, radius, j2))


def triangle(degree: int) -> int:
    """The number of (degree, order) pairs up to ``degree``."""
    return (degree + 1) * (degree + 2) // 2


def coefficient_table(
    degree: int, rng, scale: float = 1e-3
) -> tuple[np.ndarray, np.ndarray]:
    """Random fully normalised ``(C, S)`` of shape ``(degree+1, degree+1)`` with ``C[0,0] = 1`` and no sine at order 0."""
    n = np.arange(degree + 1)[:, None] * np.ones(degree + 1)
    lower = np.arange(degree + 1)[None, :] <= np.arange(degree + 1)[:, None]
    c = (
        rng.normal(size=(degree + 1, degree + 1))
        * scale
        / np.maximum(n, 1) ** 2
        * lower
    )
    s = (
        rng.normal(size=(degree + 1, degree + 1))
        * scale
        / np.maximum(n, 1) ** 2
        * lower
    )
    c[0, 0], s[:, 0] = 1.0, 0.0
    return c, s


def pack(c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The coefficient table the kernels read: the triangle of C row after row, then the triangle of S."""
    degree = c.shape[0] - 1
    rows = [(n, m) for n in range(degree + 1) for m in range(n + 1)]
    return np.array([c[n, m] for n, m in rows] + [s[n, m] for n, m in rows])


def _legendre(n: int, m: int, x: np.ndarray):
    """``P_nm(x)`` (no Condon-Shortley phase) and its derivative in ``x``, away from ``x = +-1``.

    ``P_mm = (2m - 1)!! (1 - x^2)^(m/2)``, then the recursion in the degree
    ``(n - m) P_nm = (2n - 1) x P_(n-1)m - (n + m - 1) P_(n-2)m``, which stays accurate to degree 70 where the power
    basis of the polynomial does not; and ``(x^2 - 1) P_nm' = n x P_nm - (n + m) P_(n-1)m``.
    """
    root = np.sqrt(1 - x * x)
    behind, value = np.zeros_like(x), math.prod(range(1, 2 * m, 2)) * root**m
    for k in range(m + 1, n + 1):
        behind, value = value, ((2 * k - 1) * x * value - (k + m - 1) * behind) / (k - m)
    return value, (n * x * value - (n + m) * behind) / (x * x - 1)


def harmonic_acceleration(r, c, s, mu, radius, degree=None, order=None):
    """The acceleration of the gravity potential in spherical coordinates, differentiated term by term.

    ``U = mu / R sum (radius / R)^n sum N_nm P_nm(sin phi) (C cos m lambda + S sin m lambda)``; the gradient
    ``dU/dR e_R + (1/R) dU/dphi e_phi + 1 / (R cos phi) dU/dlambda e_lambda`` is turned to Cartesian components.
    ``N_nm = sqrt((2 - delta_m0)(2n + 1)(n - m)! / (n + m)!)`` turns the normalised coefficients into the ones of
    the unnormalised ``P_nm``; only orders up to ``order`` count. Valid away from the poles.
    """
    degree = c.shape[0] - 1 if degree is None else degree
    order = degree if order is None else order
    big_r = np.linalg.norm(r, axis=1)
    sin_phi, lam = r[:, 2] / big_r, np.arctan2(r[:, 1], r[:, 0])
    cos_phi = np.sqrt(1 - sin_phi**2)
    d_r = d_phi = d_lam = 0.0
    for n in range(degree + 1):
        for m in range(min(n, order) + 1):
            norm = math.sqrt(
                (1 if m == 0 else 2)
                * (2 * n + 1)
                * math.factorial(n - m)
                / math.factorial(n + m)
            )
            p, slope = _legendre(n, m, sin_phi)
            angular = c[n, m] * np.cos(m * lam) + s[n, m] * np.sin(m * lam)
            across = m * (-c[n, m] * np.sin(m * lam) + s[n, m] * np.cos(m * lam))
            shell = norm * (radius / big_r) ** n
            d_r = d_r - (n + 1) * shell * p * angular
            d_phi = d_phi + shell * slope * cos_phi * angular
            d_lam = d_lam + shell * p * across
    d_r, d_phi, d_lam = mu / big_r * d_r / big_r, mu / big_r * d_phi, mu / big_r * d_lam
    e_r = r / big_r[:, None]
    e_phi = np.stack([-sin_phi * np.cos(lam), -sin_phi * np.sin(lam), cos_phi], axis=1)
    e_lam = np.stack([-np.sin(lam), np.cos(lam), np.zeros_like(lam)], axis=1)
    return (
        d_r[:, None] * e_r
        + (d_phi / big_r)[:, None] * e_phi
        + (d_lam / (big_r * cos_phi))[:, None] * e_lam
    )


def zonal_potential(r, c, radius, degree):
    """``sum_{n <= degree} c_n (radius / R)^n P_n(z / R) / R``: the zonal series of the potential, by NumPy's Legendre sums."""
    big_r = np.linalg.norm(r, axis=1)
    terms = c[: degree + 1] * (radius / big_r[:, None]) ** np.arange(degree + 1)
    return (
        np.array(
            [
                np.polynomial.legendre.legval(z / d, t)
                for z, d, t in zip(r[:, 2], big_r, terms)
            ]
        )
        / big_r
    )
