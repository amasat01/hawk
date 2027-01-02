"""The factorisation kernels (the library's LU and Cholesky factors, their solves, the determinant, the
stored triangle, and the solves against the transposed LU factor and against the Cholesky triangle), raised by the driver, against hawk. For each kernel: a hawk-authored twin and the
digest of both, and the built unit on random inputs against a NumPy reference stated here (the oracle:
NumPy's solve, det and cholesky)."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Matrix, Mutable, Param, Scalar, Vector, _ir
from hawk.trace import decl
from hawk.trace.kernel import Kernel
import hawk.math as m
from plane_report import with_corrections

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "factors_driver"
RNG = np.random.default_rng(20261209)
SIZE = 512


ORDERS = (2, 3, 4)


def lu_twin(n: int):
    """The hawk kernel of the LU solves and the determinant of an n x n matrix."""
    @hawk.kernel
    def luSolves(a: Matrix[n, n], b: Vector[n], c: Matrix[n, 2], x: Mutable[Vector[n]], xs: Mutable[Matrix[n, 2]],
                 det: Mutable[Scalar]):
        factor, _ = m.lu_factor(a)
        x = m.lu_solve(factor, b)
        xs = m.lu_solve(factor, c)
        det = m.det(a)
    return luSolves


def cholesky_twin(n: int):
    """The hawk kernel of the Cholesky solve and the stored triangle of an n x n matrix."""
    @hawk.kernel
    def choleskySolves(a: Matrix[n, n], b: Vector[n], x: Mutable[Vector[n]], lower: Mutable[Matrix[n, n]]):
        factor, _ = m.cholesky(a)
        x = m.cho_solve(factor, b)
        lower = factor
    return choleskySolves


@hawk.kernel
def choleskyFromSolve(l: Matrix[3, 3], b: Vector[3], x: Mutable[Vector[3]]):
    factor, _ = m.chol_from(l)
    x = m.cho_solve(factor, b)


@hawk.kernel
def factorStatus3(a: Matrix[3, 3], luFailed: Mutable[Scalar], luSecond: Mutable[Scalar], cholFailed: Mutable[Scalar],
                  cholSecond: Mutable[Scalar], eighSet: Mutable[Scalar], eighClose: Mutable[Scalar]):
    _, lu_info = m.lu_factor(a)
    _, chol_info = m.cholesky(a)
    _, _, eigh_info = m.eigh(a)
    luFailed = m.where(lu_info > 0, 1.0, 0.0)
    luSecond = m.where(lu_info == 2, 1.0, 0.0)
    cholFailed = m.where(chol_info > 0, 1.0, 0.0)
    cholSecond = m.where(chol_info == 2, 1.0, 0.0)
    eighSet = m.where(eigh_info > 0, 1.0, 0.0)
    eighClose = m.where(eigh_info == 2, 1.0, 0.0)


@hawk.kernel
def eighParts(a: Matrix[3, 3], values: Mutable[Vector[3]], first: Mutable[Vector[3]], second: Mutable[Vector[3]],
              third: Mutable[Vector[3]]):
    w, v, _ = m.eigh(a)
    values = m.vec(w[0], w[1], w[2])
    first = m.vec(v[0, 0], v[1, 0], v[2, 0])
    second = m.vec(v[0, 1], v[1, 1], v[2, 1])
    third = m.vec(v[0, 2], v[1, 2], v[2, 2])


TWINS = {"choleskyFromSolve": choleskyFromSolve, "factorStatus3": factorStatus3, "eighParts": eighParts}
for order in ORDERS:
    TWINS[f"luSolve{order}"] = lu_twin(order)
    TWINS[f"choleskySolve{order}"] = cholesky_twin(order)


def declaration(role: str, shape: str):
    """The hawk declaration of one plane of a raised factor kernel, from its report line."""
    dims = () if shape == "-" else tuple(int(d) for d in shape.split("x"))
    payload = Scalar if not dims else Vector[dims[0]] if len(dims) == 1 else Matrix[dims]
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


EPS = np.finfo(np.float64).eps


def verdict(label: str, got, want, magnitude, conditioning, order: int) -> str:
    """One report line: the worst difference per sample against its bound. A factorisation that is
    backward stable with partial pivoting (no growth on the diagonally dominant matrices drawn here)
    returns a result within c n^2 eps cond |result| of the exact one, and NumPy's within as much, so
    the two differ by at most twice that; c = 2 and the factor 2 give 4 n^2 eps cond."""
    limit = 4.0 * order**2 * EPS * conditioning * magnitude
    worst = float(np.max(np.abs(got - want) / limit))
    return f"{label}: worst difference is {worst:.3g} of its bound: {'within' if worst <= 1.0 else 'OUTSIDE'} the bound"


def status_matrices() -> np.ndarray:
    """Symmetric 3 x 3 matrices, SIZE of them: regular ones that are positive definite with well
    separated eigenvalues, and three kinds of the singular and the repeated, whose arithmetic is
    exact (small integers): a zero second pivot, a negative second diagonal and equal eigenvalues."""
    base = RNG.uniform(-1.0, 1.0, (SIZE, 3, 3))
    regular = np.einsum("nij,nkj->nik", base, base) + np.diag([1.0, 3.0, 9.0])
    singular = np.array([[1.0, 2.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
    indefinite = np.diag([4.0, -1.0, 9.0])
    repeated = 2.0 * np.eye(3)
    third = SIZE // 4
    for kind, matrix in enumerate((singular, indefinite, repeated)):
        regular[kind * third:(kind + 1) * third] = matrix
    return regular


def expected_status(matrices: np.ndarray) -> dict[str, np.ndarray]:
    """What each status must read, from NumPy alone. A zero pivot of the LU factor with partial
    pivoting falls at the first column that depends on the ones before it (rank of the leading
    columns), a failed Cholesky column at the first leading minor that is not positive definite
    (NumPy's cholesky raises on it), and the eigendecomposition reports close eigenvalues (status 2)
    when a gap of NumPy's eigenvalues is within N eps ||S||_F, the library's stated measure. The
    matrices here converge, so the status is 2 exactly when it is set."""
    lu, chol, close = [], [], []
    for matrix in matrices:
        lu.append(next((k for k in (1, 2, 3) if np.linalg.matrix_rank(matrix[:, :k]) < k), 0))
        failed = 0
        for k in (1, 2, 3):
            try:
                np.linalg.cholesky(matrix[:k, :k])
            except np.linalg.LinAlgError:
                failed = k
                break
        chol.append(failed)
        gap = np.min(np.diff(np.linalg.eigvalsh(matrix)))
        close.append(gap <= 3 * EPS * np.linalg.norm(matrix))
    lu, chol, close = np.array(lu), np.array(chol), np.array(close)
    return {"luFailed": lu > 0, "luSecond": lu == 2, "cholFailed": chol > 0, "cholSecond": chol == 2,
            "eighSet": close, "eighClose": close}


def status_checks() -> list[str]:
    """The built status unit on regular and on singular matrices: every flag equals NumPy's."""
    matrices = status_matrices()
    plane = np.ascontiguousarray(matrices.reshape(SIZE, 9).T)
    got = {name: np.zeros(SIZE) for name in ("luFailed", "luSecond", "cholFailed", "cholSecond", "eighSet", "eighClose")}
    hawk.deploy(raised("factorStatus3"), targets=("host",))(a=plane, **got)
    lines = []
    for name, want in expected_status(matrices).items():
        lines.append(f"factorStatus3 {name}: {int(want.sum())} of {SIZE} set, "
                     f"{'equal' if np.array_equal(got[name], want.astype(float)) else 'DIFFERENT'} to NumPy's")
    return lines


def eigh_checks() -> list[str]:
    """The built eigendecomposition read by element, on random symmetric matrices with separated
    eigenvalues, against NumPy's eigh. A Jacobi sweep run to convergence is backward stable, so the
    eigenvalues are within c n^2 eps ||S||_F of NumPy's and an eigenvector column within that over
    the smallest gap (Davis-Kahan), up to the sign the library fixes (largest component positive);
    the factor 2 for NumPy's own error gives 4 n^2 eps ||S||_F."""
    n = 3
    base = RNG.uniform(-1.0, 1.0, (SIZE, n, n))
    matrices = 0.5 * (base + base.transpose(0, 2, 1)) + np.diag([-4.0, 0.0, 4.0])
    plane = np.ascontiguousarray(matrices.reshape(SIZE, n * n).T)
    values, columns = np.zeros((n, SIZE)), [np.zeros((n, SIZE)) for _ in range(n)]
    hawk.deploy(raised("eighParts"), targets=("host",))(a=plane, values=values, first=columns[0], second=columns[1], third=columns[2])
    want_w, want_v = np.linalg.eigh(matrices)
    # the library's sign: the largest component of each column positive
    largest = np.take_along_axis(want_v, np.abs(want_v).argmax(axis=1)[:, None, :], axis=1)
    want_v = want_v * np.where(largest < 0, -1.0, 1.0)
    bound = 4.0 * n**2 * EPS * np.linalg.norm(matrices, axis=(1, 2))
    gap = np.min(np.diff(want_w, axis=1), axis=1)
    got_v = np.stack([plane_.T for plane_ in columns], axis=2)
    worst_w = float(np.max(np.abs(values.T - want_w).max(axis=1) / bound))
    worst_v = float(np.max(np.abs(got_v - want_v).max(axis=(1, 2)) / (bound / gap)))
    return [f"eighParts eigenvalues: worst difference is {worst_w:.3g} of its bound: "
            f"{'within' if worst_w <= 1.0 else 'OUTSIDE'} the bound",
            f"eighParts eigenvector columns: worst difference is {worst_v:.3g} of its bound: "
            f"{'within' if worst_v <= 1.0 else 'OUTSIDE'} the bound"]


def values_checks() -> list[str]:
    """The built units on random inputs, against NumPy. The matrices are diagonally dominant (the
    symmetric ones positive definite), so the conditioning is small and measured per sample."""
    def draw(*shape):
        return np.ascontiguousarray(RNG.uniform(-1.0, 1.0, (int(np.prod(shape)), SIZE)))

    def samples(plane, *shape):
        return plane.T.reshape((SIZE,) + shape)     # one leading index per sample, as NumPy's solve takes them

    lines = []
    for n in ORDERS:
        a, b, c = draw(n, n), draw(n), draw(n, 2)
        ta = samples(a, n, n) + n * np.eye(n)
        a = np.ascontiguousarray(ta.reshape(SIZE, n * n).T)
        tb, tc = samples(b, n), samples(c, n, 2)
        cond = np.linalg.cond(ta)
        x, xs, det = np.zeros((n, SIZE)), np.zeros((2 * n, SIZE)), np.zeros(SIZE)
        hawk.deploy(raised(f"luSolve{n}"), targets=("host",))(a=a, b=b, c=c, x=x, xs=xs, det=det)
        want = np.linalg.solve(ta, tb[..., None])[..., 0]
        lines.append(verdict(f"luSolve{n} vector solve", samples(x, n), want, np.abs(want).max(axis=1)[:, None],
                             cond[:, None], n))
        want = np.linalg.solve(ta, tc)
        lines.append(verdict(f"luSolve{n} matrix solve", samples(xs, n, 2), want, np.abs(want).max(axis=(1, 2))[:, None, None],
                             cond[:, None, None], n))
        lines.append(verdict(f"luSolve{n} determinant", det, np.linalg.det(ta), np.abs(np.linalg.det(ta)), cond, n))

        s = np.einsum("nij,nkj->nik", ta, ta) + n * np.eye(n)    # symmetric positive definite
        s = np.ascontiguousarray(s.reshape(SIZE, n * n).T)
        ts = samples(s, n, n)
        cond = np.linalg.cond(ts)
        x, lower = np.zeros((n, SIZE)), np.zeros((n * n, SIZE))
        hawk.deploy(raised(f"choleskySolve{n}"), targets=("host",))(a=s, b=b, x=x, lower=lower)
        want = np.linalg.solve(ts, tb[..., None])[..., 0]
        lines.append(verdict(f"choleskySolve{n} solve", samples(x, n), want, np.abs(want).max(axis=1)[:, None],
                             cond[:, None], n))
        want = np.linalg.cholesky(ts)
        lines.append(verdict(f"choleskySolve{n} triangle", samples(lower, n, n), want, np.abs(want).max(axis=(1, 2))[:, None, None],
                             cond[:, None, None], n))

    n = 3
    a, b, c = draw(n, n), draw(n), draw(n, 2)
    ta = samples(a, n, n) + n * np.eye(n)
    a = np.ascontiguousarray(ta.reshape(SIZE, n * n).T)
    tb, tc = samples(b, n), samples(c, n, 2)
    x, xs = np.zeros((n, SIZE)), np.zeros((2 * n, SIZE))
    hawk.deploy(raised("transposedSolve3"), targets=("host",))(a=a, b=b, c=c, x=x, xs=xs)
    cond = np.linalg.cond(ta)
    want = np.linalg.solve(ta.transpose(0, 2, 1), tb[..., None])[..., 0]
    lines.append(verdict("transposedSolve3 vector solve", samples(x, n), want, np.abs(want).max(axis=1)[:, None],
                         cond[:, None], n))
    want = np.linalg.solve(ta.transpose(0, 2, 1), tc)
    lines.append(verdict("transposedSolve3 matrix solve", samples(xs, n, 2), want, np.abs(want).max(axis=(1, 2))[:, None, None],
                         cond[:, None, None], n))

    s = np.einsum("nij,nkj->nik", ta, ta) + n * np.eye(n)
    plane = np.ascontiguousarray(s.reshape(SIZE, n * n).T)
    x, xs = np.zeros((n, SIZE)), np.zeros((2 * n, SIZE))
    hawk.deploy(raised("triangularSolve3"), targets=("host",))(a=plane, b=b, c=c, x=x, xs=xs)
    lower = np.linalg.cholesky(s)
    cond = np.linalg.cond(lower)
    want = np.linalg.solve(lower, tb[..., None])[..., 0]
    lines.append(verdict("triangularSolve3 lower solve", samples(x, n), want, np.abs(want).max(axis=1)[:, None],
                         cond[:, None], n))
    want = np.linalg.solve(lower.transpose(0, 2, 1), tc)
    lines.append(verdict("triangularSolve3 transposed solve", samples(xs, n, 2), want,
                         np.abs(want).max(axis=(1, 2))[:, None, None], cond[:, None, None], n))

    l, b = draw(n, n), draw(n)
    tl = np.tril(samples(l, n, n)) + 2.0 * np.eye(n)
    # the part above the diagonal is ignored: the plane keeps random values there
    plane = np.ascontiguousarray((tl + np.triu(samples(draw(n, n), n, n), 1)).reshape(SIZE, n * n).T)
    x = np.zeros((n, SIZE))
    hawk.deploy(raised("choleskyFromSolve"), targets=("host",))(l=plane, b=b, x=x)
    ts = tl @ tl.transpose(0, 2, 1)
    want = np.linalg.solve(ts, samples(b, n)[..., None])[..., 0]
    lines.append(verdict("choleskyFromSolve solve", samples(x, n), want, np.abs(want).max(axis=1)[:, None],
                         np.linalg.cond(ts)[:, None], n))
    return lines


if __name__ == "__main__":
    for name, twin in TWINS.items():
        same = _ir.digest(twin.walk) == _ir.digest(raised(name).walk)
        print(f"digest {name} equal {same}")
    print("\n".join(values_checks()))
    print("\n".join(status_checks()))
    print("\n".join(eigh_checks()))
