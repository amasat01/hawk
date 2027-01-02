"""The ray and quaternion kernels (the library's ray intersections read by element and its six
quaternion operations), raised by the driver, against hawk. For each kernel: a hawk-authored twin
and the digest of both, and the built unit on random inputs against NumPy references stated here
(the oracles: the linear system of a ray and a triangle solved by NumPy, the slab intervals of a box,
the roots of the quadratic of a sphere by NumPy's polynomial roots, and the Hamilton product written
out component by component)."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Mutable, Param, Scalar, Vector, _ir
from hawk.trace import decl
from hawk.trace.decl import Quat
from hawk.trace.kernel import Kernel
import hawk.math as m
from plane_report import with_corrections

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "geometry_driver"
RNG = np.random.default_rng(20261210)
SIZE = 512
EPS = np.finfo(np.float64).eps


@hawk.kernel
def rayHits(origin: Vector[3], direction: Vector[3], a: Vector[3], b: Vector[3], c: Vector[3], low: Vector[3],
            high: Vector[3], centre: Vector[3], radius: Scalar, reach: Scalar, triangle: Mutable[Vector[4]],
            box: Mutable[Vector[4]], sphere: Mutable[Vector[4]]):
    t = m.ray_tri(origin, direction, a, b, c, reach)
    x = m.ray_aabb(origin, direction, low, high)
    s = m.ray_sphere(origin, direction, centre, radius, reach)
    triangle = m.vec(t[0], t[1], t[2], t[3])
    box = m.vec(x[0], x[1], x[2], x[3])
    sphere = m.vec(s[0], s[1], s[2], s[3])


@hawk.kernel
def quaternionOps(q: Vector[4], p: Vector[4], v: Vector[3], product: Mutable[Quat],
                  conjugate: Mutable[Quat], reciprocal: Mutable[Quat], rotated: Mutable[Vector[3]],
                  pure: Mutable[Quat], vectorPart: Mutable[Vector[3]]):
    product = m.quat_mul(q, p)
    conjugate = m.quat_conj(q)
    reciprocal = m.quat_recip(q)
    rotated = m.quat_rotate(q, v)
    pure = m.as_pure(v)
    vectorPart = m.as_vec3(p)


TWINS = {"rayHits": rayHits, "quaternionOps": quaternionOps}


def declaration(role: str, shape: str):
    """The hawk declaration of one plane of a raised kernel, from its report line."""
    dims = () if shape == "-" else tuple(int(d) for d in shape.split("x"))
    payload = Scalar if not dims else Vector[dims[0]]
    if role == "uniform":
        return Param
    if role == "plane_in":
        return decl.Plane("in", payload)
    if role == "mutable":
        return Mutable[payload]
    raise SystemExit(f"no declaration for the role {role}")


def raised(name: str) -> Kernel:
    """The kernel hawk makes of a raised IR document and its plane report."""
    roots = _ir.new_context().load((out / f"physics_{name}.ir").read_text())
    planes = {}
    for line in (out / f"physics_{name}.planes").read_text().splitlines():
        role, plane, _, *rest = line.split()
        planes[plane] = declaration(role, rest[0] if rest else "-")
    return Kernel(f"{name}_raised", tuple(roots), with_corrections((out / f"physics_{name}.planes"), planes))


def verdict(label: str, worst: float) -> str:
    """One report line: the worst difference as a fraction of its bound."""
    return f"{label}: worst difference is {worst:.3g} of its bound: {'within' if worst <= 1.0 else 'OUTSIDE'} the bound"


def flags(label: str, got, want, certain) -> str:
    """One report line: the hit flags equal the reference's wherever its inequalities hold by more than the bound."""
    same = bool(np.array_equal(got[certain], want[certain]))
    return f"{label}: {int(certain.sum())} of {SIZE} samples decided, hit flags {'equal' if same else 'DIFFERENT'} to NumPy's"


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def ray_lines() -> list[str]:
    """A ray against a triangle, a box and a sphere, on random inputs."""
    def draw(lo, hi, *shape):
        return RNG.uniform(lo, hi, (SIZE,) + shape)

    o, a, b, c = draw(-3, 3, 3), draw(-1, 1, 3), draw(-1, 1, 3), draw(-1, 1, 3)
    d = (a + b + c) / 3 - o + draw(-0.5, 0.5, 3)
    reach = draw(1.0, 6.0)
    mid, radius = draw(-1, 1, 3), draw(0.3, 1.0)
    sd = mid - o + 0.1 * draw(-1, 1, 3)
    lo = draw(-1.5, -0.5, 3)
    hi = lo + draw(0.5, 2.0, 3)
    bd = draw(0.3, 1.0, 3) * RNG.choice([-1.0, 1.0], (SIZE, 3))
    planes = {name: np.ascontiguousarray(x.T) for name, x in
              dict(origin=o, direction=d, a=a, b=b, c=c, low=lo, high=hi, centre=mid).items()}
    # triangle and sphere use d; the box has its own direction, so the box reads `direction` too
    planes["direction"] = np.ascontiguousarray(np.where(np.arange(SIZE)[:, None] % 2 == 0, d, bd).T)
    d_used = planes["direction"].T
    triangle, box, sphere = (np.zeros((4, SIZE)) for _ in range(3))
    hawk.deploy(raised("rayHits"), targets=("host",))(**planes, radius=radius, reach=reach, triangle=triangle, box=box, sphere=sphere)
    lines = []

    # triangle: o + t d = a + u (b - a) + v (c - a), a 3 x 3 linear system (backward stable: 4 n^2 eps cond |x|)
    system = np.stack([d_used, -(b - a), -(c - a)], axis=2)
    cond = np.linalg.cond(system)
    keep = cond < 1e5
    x = np.linalg.solve(system, (a - o)[..., None])[..., 0]
    bound = 4.0 * 9 * EPS * cond * np.abs(x).max(axis=1)
    worst = float(np.max((np.abs(triangle[1:].T - x).max(axis=1) / bound)[keep]))
    lines.append(verdict("rayHits triangle t, u, v", worst))
    t, u, v = x.T
    margin = np.min([u, v, 1 - u - v, t, reach - t], axis=0)
    inside = (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= reach)
    lines.append(flags("rayHits triangle", triangle[0], inside.astype(float), keep & (margin > 10 * bound)))

    # box: the slab intervals; each end is within 4 eps (|t| + (|bound| + |o|) / |d|) per axis
    t1, t2 = (lo - o) / d_used, (hi - o) / d_used
    near, far = np.minimum(t1, t2), np.maximum(t1, t2)
    tin, tout = near.max(axis=1), far.min(axis=1)
    scale = 4.0 * EPS * (np.abs(np.stack([tin, tout], axis=1)) + ((np.abs(lo) + np.abs(hi) + 2 * np.abs(o)) / np.abs(d_used)).max(axis=1)[:, None])
    worst = float(np.max(np.abs(box[1:3].T - np.stack([tin, tout], axis=1)) / (4 * scale)))
    lines.append(verdict("rayHits box t_enter, t_exit", worst))
    inside = (tin <= tout) & (tout >= 0)
    lines.append(flags("rayHits box", box[0], inside.astype(float), np.minimum(np.abs(tin - tout), np.abs(tout)) > 10 * scale.max(axis=1)))

    # sphere: the roots of qa t^2 + 2 hb t + qc by NumPy's polynomial roots
    oc = o - mid
    qa, hb, qc = (d_used * d_used).sum(1), (oc * d_used).sum(1), (oc * oc).sum(1) - radius**2
    disc = hb**2 - qa * qc
    roots = np.array([np.sort(np.roots([x, 2 * y, z]).real) for x, y, z in zip(qa, hb, qc)])
    sq = np.sqrt(np.maximum(disc, 0.0))
    bound = 16.0 * EPS * ((np.abs(hb) + sq) / qa + (hb**2 + qa * np.abs(qc)) / (np.maximum(sq, 1e-300) * qa))
    decided = disc > 1e-3
    worst = float(np.max((np.abs(sphere[1:3].T - roots).max(axis=1) / bound)[decided]))
    lines.append(verdict("rayHits sphere t0, t1", worst))
    inside = (disc >= 0) & (roots[:, 1] >= 0) & (roots[:, 0] <= reach)
    margin = np.minimum(np.abs(roots[:, 1]), np.abs(roots[:, 0] - reach))
    lines.append(flags("rayHits sphere", sphere[0], inside.astype(float), decided & (margin > 10 * bound)))
    return lines


def hamilton(a, b):
    """The Hamilton product of quaternions (w, x, y, z) along the last axis, written out by component."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def quaternion_lines() -> list[str]:
    """The six quaternion operations on a random unit quaternion, a random quaternion and a random vector."""
    q, p, v = unit(RNG.normal(size=(SIZE, 4))), RNG.normal(size=(SIZE, 4)), RNG.normal(size=(SIZE, 3))
    product, conjugate, reciprocal, pure = (np.zeros((4, SIZE)) for _ in range(4))
    rotated, vector_part = np.zeros((3, SIZE)), np.zeros((3, SIZE))
    hawk.deploy(raised("quaternionOps"), targets=("host",))(q=np.ascontiguousarray(q.T), p=np.ascontiguousarray(p.T), v=np.ascontiguousarray(v.T),
                            product=product, conjugate=conjugate, reciprocal=reciprocal, rotated=rotated,
                            pure=pure, vectorPart=vector_part)
    star = q * np.array([1.0, -1.0, -1.0, -1.0])
    lifted = np.concatenate([np.zeros((SIZE, 1)), v], axis=1)
    turned = hamilton(hamilton(q, lifted), star)[:, 1:]
    scale = np.linalg.norm(q, axis=1) * np.linalg.norm(p, axis=1)
    # a product sums four terms, each rounded: 4 eps the sum of the term magnitudes, at most 4 |q||p|; doubled for the reference
    lines = [verdict("quaternionOps product", float(np.max(np.abs(product.T - hamilton(q, p)).max(axis=1) / (32 * EPS * scale)))),
             verdict("quaternionOps conjugate", float(np.max(np.abs(conjugate.T - star) / (EPS * np.abs(star) + 1e-300)))),
             verdict("quaternionOps reciprocal", float(np.max(np.abs(reciprocal.T - star / (q**2).sum(1)[:, None]).max(axis=1) / (16 * EPS)))),
             verdict("quaternionOps rotation", float(np.max(np.abs(rotated.T - turned).max(axis=1) / (64 * EPS * np.linalg.norm(v, axis=1))))),
             verdict("quaternionOps pure quaternion", float(np.max(np.abs(pure.T - lifted) / (EPS * np.abs(lifted) + 1e-300)))),
             verdict("quaternionOps vector part", float(np.max(np.abs(vector_part.T - p[:, 1:]) / (EPS * np.abs(p[:, 1:]) + 1e-300))))]
    return lines


if __name__ == "__main__":
    for name, twin in TWINS.items():
        same = _ir.digest(twin.walk) == _ir.digest(raised(name).walk)
        print(f"digest {name} equal {same}")
    print("\n".join(ray_lines()))
    print("\n".join(quaternion_lines()))
