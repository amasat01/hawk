"""Derivatives of the factorisation kernels, written back as C++ by the author writer.

hawk differentiates the raised kernels: the reverse derivative of the LU solve (its IR holds the solve against
the transposed factor, which the library spells `luSolveT`), and the reverse and forward derivatives of the
Cholesky solve and of the solves against the Cholesky triangle (their IR holds the triangular solves, a choice
between a matrix and a splat of zero, and the library's own symmetrisation). Each written text is built natively
as a normal build of the library and its values are checked against hawk's own run of the same derivative and
against the derivative NumPy computes in closed form (the oracle).

usage  derivative_check.py <author_text binary> <work folder> <aether folder> <facts folder> <integer header folder>
       with CXX set; the raised kernels are the ones run.sh leaves under out/factors_driver
"""
import hawk
import os
import pathlib
import re
import subprocess
import sys

import numpy as np

from hawk import _ir
from hawk.diff import jvp, vjp
from hawk.trace.kernel import Kernel

import factor_check

WRITER, WORK, AETHER, FACTS, INTEGERS = (pathlib.Path(arg) for arg in sys.argv[1:6])
ORDER, SIZE, RNG = 3, factor_check.SIZE, factor_check.RNG
EPS = factor_check.EPS


def write(derived, name: str) -> tuple[int, str]:
    """The author text of the derivative `derived` under `name`: the writer's exit code and its text or reason."""
    WORK.mkdir(parents=True, exist_ok=True)
    dump = WORK / f"{name}.dump"
    dump.write_text(_ir.dump_text(tuple(derived)))
    done = subprocess.run([WRITER, WORK, name, dump], capture_output=True, text=True, check=False)
    text = (WORK / f"{name}.h").read_text() if done.returncode == 0 else done.stdout.strip()
    return done.returncode, text


def split_parameters(signature: str) -> list[str]:
    """The parameters of a signature, cut at the commas outside angle brackets."""
    pieces, depth, start = [], 0, 0
    for at, char in enumerate(signature):
        depth += (char == "<") - (char == ">")
        if char == "," and depth == 0:
            pieces.append(signature[start:at])
            start = at + 1
    return [*pieces, signature[start:]]


def run_native(text: str, name: str, planes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Build `text` as a normal build of the library, run kernel `name` on every sample, and return the planes
    it wrote. `planes` maps each parameter to its array: a view plane has its components first, a per-sample
    scalar one value per sample; a view the kernel writes (not `const`) is returned."""
    signature = re.search(rf"void {name}\((.*?)\)\s*\{{", text, re.S).group(1)
    declarations, arguments, printing = [], [], []
    for parameter in split_parameters(signature):
        words = parameter.split()
        kind, plane = " ".join(words[:-1]), words[-1]
        if kind == "aether::SampleIndex":
            arguments.append("aether::SampleIndex::make(lane)")
        elif "View<" in kind:
            values = planes[plane]
            writes = not kind.startswith("const ")
            kind = kind.removeprefix("const ")
            declarations.append(f"std::vector<double> {plane}Data = {{{', '.join(f'{v:.17g}' for v in values.ravel())}}};")
            declarations.append(
                f"const {kind} {plane}(&{plane}Data[0], {kind}::mapping_type({kind}::extents_type({values.shape[-1]})), "
                "aether::Device{});")
            arguments.append(plane)
            if writes:
                printing.append(f'print("{plane}", {plane}Data);')
        else:
            declarations.append(f"const std::vector<double> {plane} = {{{', '.join(f'{v:.17g}' for v in planes[plane])}}};")
            arguments.append(f"{plane}[lane]")
    main = "\n".join([
        "#include <cstdint>", "#include <cstdio>", "#include <vector>", '#include "written.h"',
        "static void print(const char* name, const std::vector<double>& values) {",
        '    std::printf("%s", name);', '    for (double v : values) std::printf(" %.17g", v);', '    std::printf("\\n");', "}",
        "int main() {", *declarations,
        f"for (std::size_t lane = 0; lane < {SIZE}; ++lane) {{ {name}({', '.join(arguments)}); }}",
        *printing, "}"])
    (WORK / "written.h").write_text(text)
    (WORK / "main.cpp").write_text(main)
    built = subprocess.run(
        [os.environ["CXX"], "-std=c++20", "-O1", "-DAETHER_CPP_MODE", "-include", "raptor_facts.h", f"-I{FACTS}", f"-I{INTEGERS}", f"-I{AETHER}",
         f"-I{WORK}", WORK / "main.cpp", "-o", WORK / "native"], capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stderr
    ran = subprocess.run([WORK / "native"], capture_output=True, text=True, check=True)
    printed = {line.split()[0]: np.array([float(v) for v in line.split()[1:]]) for line in ran.stdout.splitlines()}
    return {plane: values.reshape(planes[plane].shape) for plane, values in printed.items()}


def draw(*shape):
    """One uniform plane in (-1, 1): its components first, one column per sample."""
    return RNG.uniform(-1.0, 1.0, (int(np.prod(shape)), SIZE))


def samples(plane, *shape):
    """A plane as one array per sample, as NumPy's batched solve takes them."""
    return plane.T.reshape((SIZE,) + shape)


def planar(per_sample):
    """The plane of an array that holds one matrix or vector per sample."""
    return np.ascontiguousarray(per_sample.reshape(SIZE, -1).T)


def transposed(matrices):
    """Each sample's matrix transposed."""
    return matrices.transpose(0, 2, 1)


def ratio_to_limit(difference, limit):
    """The difference as a fraction of its limit; where the limit is zero (an entry that is exactly zero, as the
    part above a triangle's diagonal) the difference must be zero too, else the fraction is infinite."""
    limit = np.broadcast_to(limit, difference.shape)
    return np.divide(difference, limit, out=np.where(difference == 0.0, 0.0, np.inf), where=limit > 0.0)


def check_derivative(name, derived, inputs, outputs, wants, limits, spelling) -> list[str]:
    """Write the derivative `derived`, run the text natively on `inputs`, and compare each output plane with
    its closed form `wants[plane]` and with hawk's run of the derivative, within `limits[plane]`.
    `outputs` maps each written plane to its component shape; `spelling` is a call the text must contain."""
    code, text = write(derived, name)
    assert code == 0, text
    assert spelling in text, f"{name}: the text lacks {spelling}"
    zeros = {plane: np.zeros((int(np.prod(shape)), SIZE)) for plane, shape in outputs.items()}
    native = run_native(text, name, {**inputs, **zeros})
    hawk_run = hawk.deploy(Kernel(name, derived), targets=("host",))(**inputs)
    lines = []
    for plane, shape in outputs.items():
        got = samples(native[plane], *shape)
        for oracle, want in (("NumPy", wants[plane]),
                             ("hawk's run", samples(np.asarray(hawk_run[plane]).reshape(-1, SIZE), *shape))):
            worst = float(np.max(ratio_to_limit(np.abs(got - want), limits[plane])))
            lines.append(f"{name} {plane}: native against {oracle}, worst difference is {worst:.3g} of its bound: "
                         f"{'within' if worst <= 1.0 else 'OUTSIDE'} the bound")
    return lines


def lu_reverse_lines() -> list[str]:
    """The written reverse derivative of the LU solve kernel, run natively against hawk's run and NumPy's."""
    n = ORDER
    a, b, c = draw(n, n), draw(n), draw(n, 2)
    ta = samples(a, n, n) + n * np.eye(n)    # diagonally dominant, so well conditioned
    a = planar(ta)
    bar_x, bar_xs, bar_det = draw(n), draw(n, 2), RNG.uniform(-1.0, 1.0, SIZE)
    inputs = {"a": a, "b": b, "c": c, "bar_x": bar_x, "bar_xs": bar_xs, "bar_det": bar_det}

    # The oracle: x = A^-1 b, xs = A^-1 c, det A, so with the solve against A^T (a linear map) of a cotangent
    # bar_b = A^-T bar_x and  bar_A = -bar_b x^T - (A^-T bar_xs) xs^T + bar_det det(A) A^-T.
    inverse_t = transposed(np.linalg.inv(ta))
    x = np.linalg.solve(ta, samples(b, n)[..., None])[..., 0]
    xs = np.linalg.solve(ta, samples(c, n, 2))
    want_b = np.einsum("nij,nj->ni", inverse_t, samples(bar_x, n))
    terms = (-np.einsum("ni,nj->nij", want_b, x), -np.einsum("nik,njk->nij", inverse_t @ samples(bar_xs, n, 2), xs),
             (bar_det * np.linalg.det(ta))[:, None, None] * inverse_t)
    # Each term is a product of at most two solves, each within c n^2 eps cond of its exact value (backward
    # stability of LU on these matrices), and the reference is within as much: 4 n^2 eps cond times the sum of the
    # magnitudes of the terms bounds the difference, per element.
    cond = np.linalg.cond(ta)[:, None, None]
    limits = {"bar_a": 4.0 * n**2 * EPS * cond * sum(np.abs(term) for term in terms),
              "bar_b": 4.0 * n**2 * EPS * cond[:, :, 0] * (np.abs(inverse_t) @ np.abs(samples(bar_x, n))[..., None])[..., 0]}
    derived = vjp(factor_check.raised(f"luSolve{ORDER}"), wrt=("a", "b"))
    return check_derivative("luSolve3_reverse", derived, inputs, {"bar_a": (n, n), "bar_b": (n,)},
                            {"bar_a": sum(terms), "bar_b": want_b}, limits, "aether::linalg::luSolveT")


# The derivatives of the Cholesky factor L = chol(S) of a symmetric S, in the symmetric convention the library's
# derivative states (S and its perturbation are symmetric; the cotangent of S is returned symmetric):
#   forward  dL = L Phi(L^-1 dS L^-T)               reverse  bar_S = sym(L^-T Phi(L^T bar_L) L^-1)
# where Phi keeps the lower triangle and halves the diagonal and bar_L is lower triangular (Murray, "Differentiation
# of the Cholesky decomposition", 2016).

def phi(matrices):
    """The lower triangle of each matrix with its diagonal halved."""
    return np.tril(matrices) - 0.5 * np.einsum("nij,ij->nij", matrices, np.eye(ORDER))


def spd_samples():
    """Symmetric positive definite matrices (as in factor_check), their Cholesky factors and condition numbers."""
    ta = samples(draw(ORDER, ORDER), ORDER, ORDER) + ORDER * np.eye(ORDER)
    s = ta @ transposed(ta) + ORDER * np.eye(ORDER)
    return s, np.linalg.cholesky(s), np.linalg.cond(s)[:, None, None]


# Each derivative below is a chain of at most STAGES stages (a solve, a product, the triangle, the symmetrisation),
# each within 4 n^2 eps cond of its exact value for a backward stable factor and solves, so the written text and
# the closed form differ by at most STAGES times that, times the sum of the magnitudes of the terms.
STAGES = 4


def stage_limit(magnitude, cond):
    """The bound for a result whose terms have the summed magnitude `magnitude`."""
    return STAGES * 4.0 * ORDER**2 * EPS * cond * magnitude


def cholesky_lines() -> list[str]:
    """The reverse and forward derivatives of the Cholesky solve kernel (the solve and the stored triangle)."""
    n = ORDER
    s, lower, cond = spd_samples()
    b, bar_x, dot_b = draw(n), draw(n), draw(n)
    bar_lower = np.tril(samples(draw(n, n), n, n))
    dot_s = samples(draw(n, n), n, n)
    dot_s = 0.5 * (dot_s + transposed(dot_s))
    inputs = {"a": planar(s), "b": b}
    inverse_s, inverse_l = np.linalg.inv(s), np.linalg.inv(lower)
    x = np.einsum("nij,nj->ni", inverse_s, samples(b, n))
    solved = np.einsum("nij,nj->ni", inverse_s, samples(bar_x, n))    # bar_b = S^-1 bar_x (S is symmetric)
    # bar_S = sym(L^-T Phi(L^T bar_L) L^-1) from the factor and -sym(bar_b x^T) from the solve
    from_factor = transposed(inverse_l) @ phi(transposed(lower) @ bar_lower) @ inverse_l
    from_solve = -np.einsum("ni,nj->nij", solved, x)
    sym = lambda matrices: 0.5 * (matrices + transposed(matrices))
    magnitude = (sym(np.abs(transposed(inverse_l)) @ np.abs(phi(transposed(lower) @ bar_lower)) @ np.abs(inverse_l))
                 + sym(np.abs(from_solve)))
    reverse_inputs = {**inputs, "bar_x": bar_x, "bar_lower": planar(bar_lower)}
    lines = check_derivative(
        "choleskySolve3_reverse", vjp(factor_check.raised("choleskySolve3"), wrt=("a", "b")), reverse_inputs,
        {"bar_a": (n, n), "bar_b": (n,)}, {"bar_a": sym(from_factor) + sym(from_solve), "bar_b": solved},
        {"bar_a": stage_limit(magnitude, cond), "bar_b": stage_limit(np.einsum("nij,nj->ni", np.abs(inverse_s),
                                                                    np.abs(samples(bar_x, n))), cond[:, :, 0])},
        "aether::linalg::triUpperT")
    # dot_x = S^-1 (dot_b - dot_S x) and dot_L = L Phi(L^-1 dot_S L^-T)
    forward_inputs = {**inputs, "dot_a": planar(dot_s), "dot_b": dot_b}
    dot_x = np.einsum("nij,nj->ni", inverse_s, samples(dot_b, n) - np.einsum("nij,nj->ni", dot_s, x))
    inner = inverse_l @ dot_s @ transposed(inverse_l)
    dot_lower = lower @ phi(inner)
    magnitude_x = np.einsum("nij,nj->ni", np.abs(inverse_s),
                            np.abs(samples(dot_b, n)) + np.einsum("nij,nj->ni", np.abs(dot_s), np.abs(x)))
    magnitude_l = np.abs(lower) @ np.abs(phi(np.abs(inverse_l) @ np.abs(dot_s) @ transposed(np.abs(inverse_l))))
    lines += check_derivative(
        "choleskySolve3_forward", jvp(factor_check.raised("choleskySolve3"), wrt=("a", "b")), forward_inputs,
        {"dot_x": (n,), "dot_lower": (n, n)}, {"dot_x": dot_x, "dot_lower": dot_lower},
        {"dot_x": stage_limit(magnitude_x, cond[:, :, 0]), "dot_lower": stage_limit(magnitude_l, cond)},
        "aether::linalg::choSolve")
    return lines


def triangular_lines() -> list[str]:
    """The reverse and forward derivatives of the kernel that solves against the Cholesky triangle: `L x = b` and
    `L^T xs = c`, differentiated in the matrix and the first right-hand side."""
    n = ORDER
    s, lower, cond = spd_samples()
    b, c, bar_x, bar_xs, dot_b = draw(n), draw(n, 2), draw(n), draw(n, 2), draw(n)
    dot_s = samples(draw(n, n), n, n)
    dot_s = 0.5 * (dot_s + transposed(dot_s))
    inputs = {"a": planar(s), "b": b, "c": c}
    inverse_l = np.linalg.inv(lower)
    x = np.einsum("nij,nj->ni", inverse_l, samples(b, n))
    xs = transposed(inverse_l) @ samples(c, n, 2)
    sym = lambda matrices: 0.5 * (matrices + transposed(matrices))
    # reverse: bar_b = L^-T bar_x; x = L^-1 b gives bar_L = -bar_b x^T and xs = L^-T c gives -xs (L^-1 bar_xs)^T,
    # on the lower triangle; then the cotangent of S as above
    bar_b = np.einsum("nji,nj->ni", inverse_l, samples(bar_x, n))
    bar_l = np.tril(-np.einsum("ni,nj->nij", bar_b, x) - xs @ transposed(inverse_l @ samples(bar_xs, n, 2)))
    want_a = sym(transposed(inverse_l) @ phi(transposed(lower) @ bar_l) @ inverse_l)
    abs_inverse = np.abs(inverse_l)
    abs_bar_l = np.abs(np.einsum("ni,nj->nij", np.einsum("nji,nj->ni", abs_inverse, np.abs(samples(bar_x, n))), np.abs(x))) \
        + np.abs(xs) @ transposed(abs_inverse @ np.abs(samples(bar_xs, n, 2)))
    magnitude = sym(transposed(abs_inverse) @ np.abs(phi(transposed(np.abs(lower)) @ np.tril(abs_bar_l))) @ abs_inverse)
    reverse_inputs = {**inputs, "bar_x": bar_x, "bar_xs": bar_xs}
    lines = check_derivative(
        "triangularSolve3_reverse", vjp(factor_check.raised("triangularSolve3"), wrt=("a", "b")), reverse_inputs,
        {"bar_a": (n, n), "bar_b": (n,)}, {"bar_a": want_a, "bar_b": bar_b},
        {"bar_a": stage_limit(magnitude, cond),
         "bar_b": stage_limit(np.einsum("nji,nj->ni", abs_inverse, np.abs(samples(bar_x, n))), cond[:, :, 0])},
        "aether::linalg::triLower")
    # forward: dot_L = L Phi(L^-1 dot_S L^-T), dot_x = L^-1 (dot_b - dot_L x), dot_xs = -L^-T dot_L^T xs
    dot_l = lower @ phi(inverse_l @ dot_s @ transposed(inverse_l))
    dot_x = np.einsum("nij,nj->ni", inverse_l, samples(dot_b, n) - np.einsum("nij,nj->ni", dot_l, x))
    dot_xs = -transposed(inverse_l) @ transposed(dot_l) @ xs
    abs_dot_l = np.abs(lower) @ np.abs(phi(abs_inverse @ np.abs(dot_s) @ transposed(abs_inverse)))
    magnitude_x = np.einsum("nij,nj->ni", abs_inverse, np.abs(samples(dot_b, n)) + np.einsum("nij,nj->ni", abs_dot_l, np.abs(x)))
    magnitude_xs = transposed(abs_inverse) @ transposed(abs_dot_l) @ np.abs(xs)
    lines += check_derivative(
        "triangularSolve3_forward", jvp(factor_check.raised("triangularSolve3"), wrt=("a", "b")),
        {**inputs, "dot_a": planar(dot_s), "dot_b": dot_b}, {"dot_x": (n,), "dot_xs": (n, 2)},
        {"dot_x": dot_x, "dot_xs": dot_xs},
        {"dot_x": stage_limit(magnitude_x, cond[:, :, 0]), "dot_xs": stage_limit(magnitude_xs, cond)},
        "aether::linalg::triLower")
    return lines


if __name__ == "__main__":
    for lines in (lu_reverse_lines, cholesky_lines, triangular_lines):
        print("\n".join(lines()))
