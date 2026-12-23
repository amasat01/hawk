"""The cost of a written derivative: its size, its build time and its run time per sample against the primal's.

For one kernel of the pilot the primal (the author's C++) and the forward derivative hawk writes from the raised
kernel are built at -O3 as a normal build of the library and run on 1e5 samples in one program that alternates the
two, seven rounds, so that load on the machine falls on both alike. Reports lines, build seconds (each alone) and the
median nanoseconds per sample.
"""

import os
import pathlib
import re
import statistics
import subprocess
import tempfile
import time

import hawk
from hawk.diff import jvp
from hawk.errors import HawkError

from pilot_common import HERE, J2, MU, RADIUS

SAMPLES = 100_000
ROUNDS = 7
#: The value every element of a plane of that name takes at the first sample; the rest vary by a slow wave around it.
BASE = {
    "position": 1.0e7,
    "centre": 0.0,
    "attitude": 0.5,
    "coefficients": 1.0e-3,
    "header": 8,
    "long_header": 70,
}
UNIFORM = {"mu": MU, "radius": RADIUS, "j2": J2}
VIEW = re.compile(
    r"View<(?:const )?(?:std::)?(double|int32_t),\s*(?:aether::)?extents<([^>]*)>>\s*(\w+)"
)


def split_parameters(declared: str) -> list[str]:
    """``declared`` cut at the commas outside angle brackets, each piece on one line."""
    pieces, depth, start = [], 0, 0
    for at, char in enumerate(declared + ","):
        depth += (char == "<") - (char == ">")
        if char == "," and depth == 0:
            pieces.append(" ".join(declared[start:at].split()))
            start = at + 1
    return pieces


def planes(text: str, name: str) -> tuple[list[str], list[tuple[str, str, int]]]:
    """The parameters of function ``name`` in ``text``: its argument expressions and its views ``(plane, element, rank)``.

    A view is ``(plane, element type, components)`` with 1 component for a scalar plane.
    """
    declared = re.search(rf"void {name}\((.*?)\)\s*\{{", text, re.S).group(1)
    arguments, views = [], []
    for parameter in split_parameters(declared):
        if "View<" in parameter:
            element, extent, plane = VIEW.search(parameter).groups()
            views.append(
                (
                    plane,
                    "std::int32_t" if element == "int32_t" else "double",
                    1
                    if extent.endswith("dyn") and "," not in extent
                    else int(extent.split(",")[0]),
                )
            )
            arguments.append(plane)
        elif "SampleIndex" in parameter:
            arguments.append("aether::SampleIndex::make(lane)")
        else:
            arguments.append(f"{UNIFORM[parameter.split()[-1]]:.17g}")
    return arguments, views


def program(calls: list[str], views: dict, headers: list[str], rounds: int) -> str:
    """A ``main`` that calls each of ``calls`` on every sample, ``rounds`` times in turn, and prints seconds per round."""
    lines = [
        "#include <chrono>",
        "#include <cmath>",
        "#include <cstdint>",
        "#include <cstdio>",
        "#include <vector>",
        *(f'#include "{h}"' for h in headers),
        "int main() {",
        f"  const std::size_t n = {SAMPLES};",
    ]
    for plane, (element, parts) in views.items():
        base = BASE.get(plane.removeprefix("dot_"), 1.0)
        written = plane.endswith("acceleration")
        extents = (
            f"aether::extents<{parts}, aether::dyn>"
            if parts > 1
            else "aether::extents<aether::dyn>"
        )
        kind = f"aether::View<{'' if written else 'const '}{element}, {extents}>"
        lines.append(f"  std::vector<{element}> {plane}Data({parts} * n);")
        lines.append(
            f"  for (std::size_t k = 0; k < {plane}Data.size(); ++k) "
            f"{plane}Data[k] = {element}({base} * (1.0 + 0.5 * std::sin(0.001 * k)));"
        )
        lines.append(
            f"  {kind} {plane}(&{plane}Data[0], {kind}::mapping_type({kind}::extents_type(n)), aether::Device{{}});"
        )
    lines += [
        "  double sink = 0.0;",
        f"  for (int round = 0; round < {rounds}; ++round) {{",
    ]
    for index, call in enumerate(calls):
        lines += [
            "    { auto start = std::chrono::steady_clock::now();",
            f"      for (std::size_t lane = 0; lane < n; ++lane) {{ {call} }}",
            "      auto stop = std::chrono::steady_clock::now();",
            f'      std::printf("{index} %.9g\\n", std::chrono::duration<double>(stop - start).count()); }}',
        ]
    sink = " + ".join(f"{p}Data[0]" for p in views if p.endswith("acceleration"))
    lines += ["  }", f"  sink = {sink};", '  std::fprintf(stderr, "%g\\n", sink);', "}"]
    return "\n".join(lines)


def build(source: pathlib.Path, folder: pathlib.Path, include: list[str]) -> float:
    """Compile ``source`` at -O3 as a normal build of the library; the seconds it takes."""
    compiler, headers = os.environ.get("CXX", "c++"), os.environ["AERIE_AETHER_SRC"]
    start = time.perf_counter()
    done = subprocess.run(
        [
            compiler,
            "-std=c++23",
            "-O3",
            f"-I{headers}",
            *[f"-I{i}" for i in include],
            str(source),
            "-o",
            str(source.with_suffix("")),
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, (
        f"{source.name}: {done.stderr.strip().splitlines()[:2]}"
    )
    return time.perf_counter() - start


def cost(
    entry: str, name: str, wrt: tuple[str, ...], define: list[str] | None = None
) -> dict:
    """The size, build times and run times of the forward derivative of kernel ``name`` against its primal.

    When the path cannot write the derivative, its fields are ``None`` and ``refusal`` holds the sentence; the primal
    and the time hawk takes to raise and differentiate are still measured.
    """
    build_request = {
        "entry": str(HERE / entry),
        "roots": [str(HERE)],
        "include": [str(HERE)],
        "define": define or [],
    }
    primal_text = (HERE / "gravity.h").read_text()
    start = time.perf_counter()
    kernel = hawk.raise_kernel(build_request, f"pilot::{name}")
    raised_s = time.perf_counter() - start
    start = time.perf_counter()
    derivative = jvp(kernel, wrt=wrt)
    derived_s = time.perf_counter() - start
    result = {"kernel": name, "raise_s": raised_s, "jvp_s": derived_s, "refusal": None}
    try:
        written = hawk.write_kernel(derivative, name=f"{name}_forward")
    except HawkError as error:
        written, result["refusal"] = None, " ".join(str(error).split())
    macros = "".join(f"#define {d.replace('=', ' ')}\n" for d in define or [])
    with tempfile.TemporaryDirectory() as folder_name:
        folder = pathlib.Path(folder_name)
        (folder / "primal.h").write_text(macros + f'#include "{HERE / "gravity.h"}"\n')
        primal_args, primal_views = planes(primal_text, name)
        calls, headers, views = (
            [f"pilot::{name}({', '.join(primal_args)});"],
            ["primal.h"],
            dict((p, (e, c)) for p, e, c in primal_views),
        )
        sources = [("primal", ["primal.h"], calls[0], {p: v for p, v in views.items()})]
        if written is not None:
            (folder / "derivative.h").write_text(written)
            derived_args, derived_views = planes(written, f"{name}_forward")
            calls.append(f"{name}_forward({', '.join(derived_args)});")
            headers.append("derivative.h")
            derived = {p: (e, c) for p, e, c in derived_views}
            views.update(derived)
            sources.append(("derivative", ["derivative.h"], calls[1], derived))
        for label, own_headers, call, own in sources:
            source = folder / f"{label}.cpp"
            source.write_text(program([call], own, own_headers, 1))
            result[f"build_{label}_s"] = build(source, folder, [str(folder)])
        both = folder / "both.cpp"
        both.write_text(program(calls, views, headers, ROUNDS))
        build(both, folder, [str(folder)])
        ran = subprocess.run(
            [str(folder / "both")], capture_output=True, text=True, check=True
        ).stdout.split("\n")
    times = {index: [] for index in range(len(calls))}
    for line in filter(None, ran):
        index, value = line.split()
        times[int(index)].append(float(value))
    result["ns_primal"] = statistics.median(times[0]) / SAMPLES * 1e9
    if written is not None:
        result.update(
            lines=len(written.splitlines()),
            ns_derivative=statistics.median(times[1]) / SAMPLES * 1e9,
        )
    return result


def report(label: str, found: dict) -> None:
    """One COST line, or a NOT EXPRESSIBLE line for the derivative text when it could not be written."""
    primal = f"primal {found['ns_primal']:.1f} ns per sample, build {found['build_primal_s']:.1f} s"
    if found["refusal"] is not None:
        print(
            f"COST {label}: raise {found['raise_s']:.0f} s, jvp {found['jvp_s']:.0f} s, {primal}; derivative not written"
        )
        print(
            f"NOT EXPRESSIBLE: the written derivative of {label}: {found['refusal'][:300]}"
        )
        return
    print(
        f"COST {label}: derivative {found['lines']} lines, build {found['build_derivative_s']:.1f} s against "
        f"{found['build_primal_s']:.1f} s, run {found['ns_derivative']:.1f} ns per sample against "
        f"{found['ns_primal']:.1f} ns ({found['ns_derivative'] / found['ns_primal']:.1f}x); raise {found['raise_s']:.0f} s, "
        f"jvp {found['jvp_s']:.0f} s",
        flush=True,
    )


def run_cost() -> list[float]:
    """The run time of a degree known at run time at a declared maximum of 70: masked loops against loops that leave early.

    One program alternates three calls over 1e5 samples, seven rounds: the masked kernel and the early-exit kernel
    with a loaded degree and order of 8, and the early-exit kernel with a loaded degree and order of 70. Prints the
    median nanoseconds per sample of each, in that order, and the load on the machine the numbers were taken under.
    """
    define = "#define PILOT_MAX_DEGREE 70\n"
    text = (HERE / "gravity.h").read_text()
    calls, views = [], {}
    for name, header, acceleration in (
        ("harmonicGravityLoaded", "header", "masked_acceleration"),
        ("harmonicGravityBounded", "header", "bounded_acceleration"),
        ("harmonicGravityBounded", "long_header", "long_acceleration"),
    ):
        arguments, found = planes(text, name)
        rename = {"header": header, "acceleration": acceleration}
        calls.append(
            f"pilot::{name}({', '.join(rename.get(a, a) for a in arguments)});"
        )
        for plane, element, parts in found:
            views[rename.get(plane, plane)] = (element, parts)
    with tempfile.TemporaryDirectory() as folder_name:
        folder = pathlib.Path(folder_name)
        (folder / "primal.h").write_text(define + f'#include "{HERE / "gravity.h"}"\n')
        source = folder / "run.cpp"
        source.write_text(program(calls, views, ["primal.h"], ROUNDS))
        build(source, folder, [str(folder)])
        ran = subprocess.run(
            [str(folder / "run")], capture_output=True, text=True, check=True
        ).stdout.split("\n")
    times = {index: [] for index in range(len(calls))}
    for line in filter(None, ran):
        index, value = line.split()
        times[int(index)].append(float(value))
    ns = [statistics.median(times[i]) / SAMPLES * 1e9 for i in range(len(calls))]
    load = os.getloadavg()[0]
    print(
        f"COST step 4 loaded harmonics, declared degree 70, {ROUNDS} interleaved rounds of {SAMPLES} samples at -O3: "
        f"masked at loaded degree 8 {ns[0]:.0f} ns per sample, early exit at loaded degree 8 {ns[1]:.0f} ns, "
        f"early exit at loaded degree 70 {ns[2]:.0f} ns; one-minute load average on the machine {load:.1f} "
        f"({os.cpu_count()} cores)"
    )
    return ns


def harmonic_terms(degree: int) -> int:
    """The (degree, order) pairs of a spherical sum to ``degree``: the work of one sample, in terms."""
    return (degree + 1) * (degree + 2) // 2


def check_cost_follows_loaded_degree(ns: list[float]) -> bool:
    """Whether the early-exit kernel's cost follows the loaded degree and the masked kernel's does not.

    The reference is the term count of the sum: a kernel that stops at the loaded degree 8 does ``harmonic_terms(8)`` terms
    and one that runs to the declared 70 does ``harmonic_terms(70)``, about 57 times more. The floor is a quarter of that
    ratio, so the load of a machine that is not idle cannot turn the row red while a kernel that ignored the loaded degree
    (a ratio of 1) cannot pass. Prints one ``COST LEG`` line per comparison.
    """
    floor = harmonic_terms(70) / harmonic_terms(8) / 4
    ok = True
    for what, ratio in (
        ("early exit at loaded degree 70 against 8", ns[2] / ns[1]),
        ("masked against early exit, both at loaded degree 8", ns[0] / ns[1]),
    ):
        state = "PASS" if ratio >= floor else "RED"
        ok &= ratio >= floor
        print(f"COST LEG step 4 {what}: {state} (ratio {ratio:.1f}, floor {floor:.1f} from the term counts)")
    return ok


def main() -> None:
    """Print one COST line per step, then the loaded-degree kernel at larger declared maxima."""
    steps = (
        ("step 1 J2", "j2Gravity", None),
        ("step 2 J2 in body axes", "j2GravityRotated", None),
        ("step 3 harmonics 4x4", "harmonicGravity", None),
    )
    for label, name, define in steps:
        report(label, cost("entry.cpp", name, ("position",), define))
    for top in (8, 20, 70):
        label = f"step 4 loaded harmonics, declared degree {top}"
        report(
            label,
            cost(
                "entry.cpp",
                "harmonicGravityLoaded",
                ("position",),
                [f"PILOT_MAX_DEGREE={top}"],
            ),
        )
    if not check_cost_follows_loaded_degree(run_cost()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
