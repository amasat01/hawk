"""What every pilot check shares: raising a pilot kernel through hawk and the planes the checks feed it."""

import pathlib

import numpy as np

import hawk

HERE = pathlib.Path(__file__).resolve().parent
RNG = np.random.default_rng(20261208)

#: Earth-like constants: gravitational parameter, equatorial radius, J2.
MU, RADIUS, J2 = 3.986004418e14, 6378137.0, 1.08262668e-3


def raise_pilot(name: str, entry: str = "entry.cpp", define: list[str] | None = None):
    """The kernel ``pilot::name`` of the pilot file ``entry`` raised to a hawk kernel, with the macros ``define``."""
    build = {
        "entry": str(HERE / entry),
        "roots": [str(HERE)],
        "include": [str(HERE)],
        "define": define or [],
    }
    return hawk.raise_kernel(build, f"pilot::{name}")


def positions(samples: int) -> np.ndarray:
    """Positions ``(samples, 3)`` between 1.1 and 3 radii of a body at the origin, off the axes."""
    direction = RNG.normal(size=(samples, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    return direction * RNG.uniform(1.1 * RADIUS, 3 * RADIUS, samples)[:, None]


def quaternions(samples: int) -> np.ndarray:
    """Unit quaternions ``(samples, 4)`` in the order ``(w, x, y, z)``."""
    q = RNG.normal(size=(samples, 4))
    return q / np.linalg.norm(q, axis=1)[:, None]
