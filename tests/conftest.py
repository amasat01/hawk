# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Session fixtures for the artifact rows.

ONE built bundle per (kernel, kind, scalar mode) shape, in a session tmpdir,
under ONE session cache directory — so the content-closure cache is exercised
across the whole session and no row pays for another's compile. Every row that
LOADS or RUNS an artifact takes ``built``; rows that only read text take the
piece they need.
"""

from __future__ import annotations

import functools
import os
import pathlib
import platform
import re
import shutil
import subprocess
import threading

import _deployable as D
import numpy as np
import pytest

import hawk
import hawk.artifact
from hawk._place import as_target
from hawk.errors import ToolchainAbsentError

BOTH = ("cuda", "host")


# --------------------------------------------------------------------------------------------------------------------------
# ``--host-only``: run the host rows of every fixture that also builds for a device.
#
# A fixture or a row that builds ``targets=("cuda", "host")`` needs the device toolchain for its device half, and without it the
# whole row reports toolchain-absent, its host half unrun. With ``--host-only`` every build of the tests (``hawk.build``)
# keeps its host targets only, and a row that needs a device (``refuse_device_row``) is skipped with the
# reason. The default run builds what the test asks.
# --------------------------------------------------------------------------------------------------------------------------
_HOST_ONLY = False


def pytest_addoption(parser):
    parser.addoption(
        "--host-only",
        action="store_true",
        default=False,
        help="build only the host targets of every fixture and skip the rows that need a device",
    )


def refuse_device_row() -> None:
    """Skip the calling row when the session is ``--host-only``: it needs a device build or a device array."""
    if _HOST_ONLY:
        pytest.skip("--host-only: this row needs a device")


#: The settings of a build that mean something to a device only.
_DEVICE_SETTINGS = ("fold_rows", "fast_entries", "launch_bounds")


def _host_targets_only(build):
    """``build`` (``hawk.build``) asked for its host targets only: the device targets, and the
    settings and options that name a device, are left out of the call."""

    @functools.wraps(build)
    def host_only(*args, **kwargs):
        import dataclasses

        from hawk.targets import DEFAULT_TARGETS, TARGETS

        asked = tuple(kwargs.pop("targets", DEFAULT_TARGETS))
        device = tuple(
            t
            for t in asked
            if TARGETS.get(t) is not None and TARGETS[t].entry == "device"
        )
        kept = tuple(t for t in asked if t not in device)
        if not kept:
            pytest.skip("--host-only: this row builds for a device only")
        if device:
            if kwargs.get("options"):
                kwargs["options"] = {
                    k: v
                    for k, v in kwargs["options"].items()
                    if k.partition(".")[0] not in device
                }
            if kwargs.get("settings") is not None:
                kwargs["settings"] = dataclasses.replace(
                    kwargs["settings"], **dict.fromkeys(_DEVICE_SETTINGS)
                )
        return build(*args, targets=kept, **kwargs)

    return host_only


def pytest_configure(config):
    global _HOST_ONLY
    _HOST_ONLY = config.getoption("--host-only")
    if _HOST_ONLY:
        import importlib

        import hawk.artifact

        # the test modules import these names after this hook, so each gets the host-only form; hawk.deploy reads the
        # build from its module, so the module's name is replaced too
        build_module = importlib.import_module("hawk.artifact.build")
        build_module.build_bundle = _host_targets_only(build_module.build_bundle)
        hawk.build = build_module.build_bundle


#: ``(bundle name, kernels, kwargs)`` — the fixture set rows ///
#: / build between them.
_UNITS = (
    ("axpb", [D.axpb], {}),
    ("vec3", [D.vec3_scale], {}),
    ("vec3_f32", [D.vec3_scale], {"precision": "float32"}),
    ("mat", [D.mat_apply], {}),
    ("multi", [D.two_outputs], {}),
    ("gather", [D.gather], {}),
    ("energy", [D.energy], {}),
    ("speed", [D.speed], {}),
    ("scatter", [D.scatter], {}),
    ("fraction", [D.fraction], {}),
    ("spin", [D.spin], {}),
    ("two_wire", [D.two_wire], {}),
    ("vocab", [D.vocab], {}),
    ("scatter_c_plain", [D.scatter_c], {}),
    ("scatter_c_comp", [D.scatter_c], {"kind": D.COMPENSATED}),
    ("diag_guarded", [D.diagnostic], {}),
    ("diag_free", [D.diagnostic], {"kind": D.MASK_FREE}),
    ("diag_one_mask", [D.diagnostic_two], {}),
    ("diag_two_masks", [D.diagnostic_two], {"kind": D.TWO_MASKS}),
)


@pytest.fixture(autouse=True)
def current_card_restored(request):
    """After a device row, the card that was current before it is current again. JAX, CuPy, Torch and Warp each make a
    card current as they work, and a row that left another card current would move the next row's arrays off the card
    its streams name."""
    if request.node.get_closest_marker("gpu") is None:
        yield
        return
    try:
        import cupy
    except ImportError:
        yield
        return
    card = cupy.cuda.runtime.getDevice()
    yield
    cupy.cuda.runtime.setDevice(card)


@pytest.fixture(scope="session")
def cache_dir(tmp_path_factory) -> str:
    return str(tmp_path_factory.mktemp("hawk_compile_cache"))


@pytest.fixture(scope="session")
def built(tmp_path_factory, cache_dir) -> dict:
    """Every fixture bundle, built once. ``{name: Bundle}``.

    Host side under the EXACT ``native`` profile: the rows that run these
    bundles compare the host results with NumPy references and the serial
    oracle bit for bit, which only the exact profiles promise (the default
    fast profile contracts ``a*b + c`` into FMAs)."""
    root = tmp_path_factory.mktemp("hawk_artifacts")
    out = {}
    for name, kernels, kw in _UNITS:
        out[name] = hawk.build(
            kernels,
            pathlib.Path(root) / name,
            targets=BOTH,
            cache_dir=cache_dir,
            options={"host.profile": "native"},
            **kw,
        )
    return out


def pytest_collection_modifyitems(config, items):
    """Skip ``wall_clock`` rows (measured run times) unless HAWK_WALL_CLOCK_ROWS is set."""
    if os.environ.get("HAWK_WALL_CLOCK_ROWS"):
        return
    skip = pytest.mark.skip(reason="measured-time row; set HAWK_WALL_CLOCK_ROWS=1")
    for item in items:
        if "wall_clock" in item.keywords:
            item.add_marker(skip)


def sidecar_of(bundle, name: str) -> dict:
    """The named artifact's description out of a built bundle."""
    return next(a.description for a in bundle.artifacts if a.name == name)


def cuda_target(desc: dict) -> dict:
    """The cuda target's part of a unit description (its stated, measured and figures records)."""
    return desc["targets"]["cuda"]


def device_image(bundle, name: str) -> pathlib.Path:
    """The device image file of unit ``name`` of ``bundle``, as its build record states it, refused by name where it states
    none: no target of the unit makes one, or the build was stored before builds stated their images."""
    image = next(a for a in bundle.artifacts if a.name == name).image
    if image is None:
        raise AssertionError(
            f"kernel {name!r}: its stored build states no device image file: none of its targets makes one, or the build "
            f"was stored before builds stated their images and must be built again: empty the store with "
            f"hawk.artifact.reset(cache_dir) and build again"
        )
    return image


def device_spill_stores(bundle, name: str) -> list[int]:
    """The bytes each device entry of ``name`` spills to local memory: the sidecar's ptxas figures when the build made a
    CUBIN, else ``ptxas`` on the PTX image its build record states (the frame the driver would build); the test is skipped when
    there is no ``ptxas``."""
    target = cuda_target(sidecar_of(bundle, name))
    if target["format"] == "cubin":
        return [row["spill_store_B"] for row in target["figures"].values()]
    tool = shutil.which("ptxas")
    if tool is None:
        pytest.skip("PTX only and no ptxas on PATH: no spill figures to read")
    ptx = device_image(bundle, name)
    arch = re.search(r"^\.target (sm_\d+)", ptx.read_text(), re.M).group(1)
    log = subprocess.run(
        [tool, "-v", f"-arch={arch}", str(ptx), "-o", os.devnull],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    return [int(n) for n in re.findall(r"(\d+) bytes spill stores", log)]


def declared(kernel, arrays: dict) -> dict:
    """``arrays`` cut to the planes ``kernel`` declares. A derivative binds what its body reads (a primal
    input, or a seed, that its body does not read is no slot of it), and a run refuses a name that is none."""
    names = {n for _, n in kernel.arg_spec}
    return {k: v for k, v in arrays.items() if k in names}


def _launch(bundle, name, target, planes):
    """The plan of ``name`` bound over ``planes``, through hawk's own verbs: under the host structure over host arrays, under the
    device structure over device arrays (a device row also needs a device, as ``refuse_device_row`` says)."""
    if target == "host":
        return hawk.plan(hawk.load(bundle.directory, name)).bind(**planes)
    refuse_device_row()
    return hawk.plan(hawk.load(bundle.directory, name), hawk.DeviceKernel).bind(
        **planes
    )


def deploy_for(kernels, cache_dir, targets):
    """The plans of ``kernels`` built for ``targets``: they run where the arrays they are given live."""
    return hawk.deploy(kernels, cache_dir=cache_dir, targets=targets)


def device_array(values, xp):
    """``values`` (a NumPy array) in the memory ``xp`` (NumPy, or the device array library) holds its arrays in, copied by the
    door and read by ``xp.from_dlpack``."""
    return values if xp is np else xp.from_dlpack(hawk.asarray(values, device="cuda:0"))


def _xp(target):
    if target == "host":
        return np
    refuse_device_row()
    try:
        import cupy
    except ModuleNotFoundError as absent:
        if absent.name != "cupy":
            raise
        raise ToolchainAbsentError(
            f"a device row needs cupy: {absent}", toolchain="cupy"
        ) from absent
    return cupy


class Place:
    """Where a row's arrays live: ``library`` is NumPy on the host and cupy on the card. A row written over a ``place`` makes every
    array with it and reads every result back with ``host``, so the same oracle holds on both."""

    def __init__(self, library):
        self.library = library

    def array(self, values, dtype=None):
        """A copy of ``values`` in this place's memory."""
        return self.library.array(np.asarray(values, dtype=dtype))

    def zeros(self, shape, dtype=np.float64):
        return self.library.zeros(shape, dtype=dtype)

    def cell(self, value: int):
        """A one-element ``uint32`` condition cell."""
        return self.array([value], np.uint32)

    def host(self, values):
        """``values`` (an array of this place, or a tree of them) as NumPy arrays."""
        if isinstance(values, (tuple, list)):
            return type(values)(self.host(v) for v in values)
        if isinstance(values, dict):
            return {k: self.host(v) for k, v in values.items()}
        return values.get() if hasattr(values, "get") else np.asarray(values)


@pytest.fixture(params=["host", pytest.param("card", marks=pytest.mark.gpu)])
def place(request):
    """The place a row runs in: the host, and the card through cupy for the gpu-marked twin."""
    return Place(_xp("host" if request.param == "host" else "device"))


#: The first driver version (``cudaDriverGetVersion``) whose graphs take conditional IF_ELSE and SWITCH arms.
CONDITIONAL_ARMS_DRIVER = 12080


@pytest.fixture
def conditional_arms(place):
    """Skip a card row that records an IF_ELSE or SWITCH arm when the driver is older than CUDA 12.8; a host row, and a card
    row on a newer driver, run."""
    if place.library is np:
        return
    version = place.library.cuda.runtime.driverGetVersion()
    if version < CONDITIONAL_ARMS_DRIVER:
        pytest.skip(
            f"conditional graph arms need a driver of CUDA 12.8 or later (this machine: {version // 1000}.{version % 1000 // 10})"
        )


__all__ = ["BOTH", "sidecar_of"]


def one_cell_outputs(built, kernel) -> set:
    """The planes of ``kernel`` that hold one number the launch makes: a sample sum the library folds its rows into, or the stored
    gradient of a parameter. The library's own scratch (a cut, a compensation plane) is not one."""
    sidecar = sidecar_of(built, kernel.name)
    cells = sidecar.get("cells", {})
    return {
        name
        for role, name in kernel.arg_spec
        if role == "plane_out"
        and not cells.get(name, {}).get("internal")
        and (name in cells or name not in sidecar["zeroed_outputs"])
    }


def sum_bound(terms, dtype=np.float64) -> float:
    """Largest gap between two orderings of one sum of ``terms`` in ``dtype``.

    Each ordering is within ``(k-1)u*sum|x|`` of the exact sum (``k`` terms, ``u = eps/2``).
    """
    magnitude = np.abs(np.asarray(terms, dtype=np.float64))
    return max(magnitude.size - 1, 0) * np.finfo(dtype).eps * float(magnitude.sum())


def fd_bound(step, magnitude) -> float:
    """Roundoff of a central difference of step ``step``: two evaluations each carry
    ``eps*magnitude``, divided by ``2*step``. Exact for a quadratic, which has no truncation."""
    return np.finfo(np.float64).eps * float(magnitude) / step


def assert_within(got, want, bound):
    """``|got - want| <= bound`` element by element, ``bound`` a scalar or one value per element."""
    gap = np.abs(np.asarray(got, dtype=np.float64) - np.asarray(want, dtype=np.float64))
    assert (gap <= bound).all(), f"gap {gap} beyond the bound {bound}"


def held_planes(description):
    """The names of the per-sample scratch planes (``hd<k>``) anywhere in a host view's ``team_planes``."""
    found = set()

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "team_planes" and isinstance(value, dict):
                    found.update(p for p in value if p.startswith("hd"))
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(description)
    return found


def host_storage(bundle, name: str) -> tuple[set, int, int]:
    """Where the host backend keeps the held values of kernel ``name``, as its descriptions state it: the held planes
    listed anywhere in them, and the count and bytes of the values each of its units states as ``local_arrays`` (the
    generated function's own arrays), summed. A cut kernel's units are its artifacts ``name`` and ``name_<k>``."""
    unit = re.compile(rf"{re.escape(name)}(_\d+)?")
    views = [
        as_target(a.description, "host")
        for a in bundle.artifacts
        if unit.fullmatch(a.name)
    ]
    local = [view["local_arrays"] for view in views if "local_arrays" in view]
    planes = set().union(*(held_planes(view) for view in views))
    return (
        planes,
        sum(entry["values"] for entry in local),
        sum(entry["bytes"] for entry in local),
    )


def roundoff(precision: str) -> float:
    """The unit roundoff ``u`` of a build's ``precision`` (``"float64"`` or ``"float32"``)."""
    return 2.0**-53 if precision == "float64" else 2.0**-24


def gamma(k: int, precision: str) -> float:
    """``gamma(k) = k u / (1 - k u)``: the relative error bound of a sum of ``k`` products, each operand exact."""
    u = roundoff(precision)
    return k * u / (1 - k * u)


def normal_equations_bound(j, r, x, damping, precision):
    """The componentwise error of solving ``(J^T J + damping I) x = J^T r``: forming ``J^T J`` and ``J^T r`` moves each
    by ``gamma(rows)`` of ``|J^T| |J|`` and ``|J^T| |r|``, the Cholesky solve by ``gamma(3 cols)`` of ``|J^T| |J|``, and
    ``|G^-1|`` carries both to ``x``; then ``u |x|`` for its rounding."""
    rows, cols = j.shape
    carry = np.abs(np.linalg.inv(j.T @ j + damping * np.eye(cols)))
    gram = np.abs(j.T) @ np.abs(j)
    moved = gamma(rows, precision) * np.abs(j.T) @ np.abs(r) + (
        gamma(rows, precision) + gamma(3 * cols, precision)
    ) * gram @ np.abs(x)
    return carry @ moved + roundoff(precision) * np.abs(x)


def run_threads(fns):
    """Start every callable at once; return ``(results, errors)`` by index."""
    barrier = threading.Barrier(len(fns))
    results, errors = [None] * len(fns), [None] * len(fns)

    def work(i):
        barrier.wait()
        try:
            results[i] = fns[i]()
        except BaseException as exc:  # noqa: BLE001
            errors[i] = exc

    pool = [threading.Thread(target=work, args=(i,)) for i in range(len(fns))]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    return results, errors


def avx512() -> bool:
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    try:
        with open("/proc/cpuinfo") as f:
            return "avx512f" in f.read()
    except OSError:
        return False


# --------------------------------------------------------------------------------------------------------------------------
# The gate's outcome for an absent toolchain.
#
# A row whose failure is the product's own refusal for a toolchain this machine lacks is reported `toolchain-absent` (letter T):
# its own count, not passed, failed, error or skipped. It exits early (the refusal is raised by the first thing that needs the
# toolchain, in the test or in the fixture that builds for it); a session with only passed and toolchain-absent rows exits 0, and
# "N toolchain-absent" is always printed. Every other failure, including one in a row that needs an absent toolchain but fails
# for another reason, stays failed.
# --------------------------------------------------------------------------------------------------------------------------
import sys

_ABSENT = "toolchain-absent"


@functools.lru_cache(maxsize=None)
def toolchains() -> dict:
    """The host-feature probes of the rows that declare ``needs_toolchain``, once per session: ``name -> (present, what)``.

    No compiler is probed here: a missing compiler reaches a row as the ``ToolchainAbsentError`` a backend's ``machine`` answers.
    """
    x86 = platform.machine().lower() in ("x86_64", "amd64")
    linux = sys.platform.startswith("linux")
    return {
        "x86-64": (x86, f"host is {platform.machine()}, not x86-64"),
        "linux": (
            linux and os.path.isdir("/proc"),
            f"host is {sys.platform}: no /proc, ulimit -v address cap, ldd or dynamic symbol table",
        ),
        "linux-tools": (
            linux and shutil.which("ldd") is not None,
            "ldd is not on PATH",
        ),
        "avx512": (avx512(), "no AVX-512"),
    }


def absent_toolchain(exc: BaseException) -> str | None:
    """The absent toolchain this failure is the typed refusal for, else ``None``.

    Only by type: the product's :class:`~hawk.errors.ToolchainAbsentError` (its ``toolchain`` attribute names which)
    anywhere in the cause chain. A row that asserts on a tool the product does not itself refuse for declares it with
    ``@pytest.mark.needs_toolchain("<name>")``, which raises the same type from setup when the probe says it is absent.
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ToolchainAbsentError):
            return exc.toolchain or "unknown"
        exc = exc.__cause__ or exc.__context__
    return None


def pytest_runtest_setup(item):
    for mark in item.iter_markers("needs_toolchain"):
        name = mark.args[0]
        ok, what = toolchains()[name]
        if not ok:
            raise ToolchainAbsentError(
                f"{item.name} needs {name}: {what}", toolchain=name
            )


def pytest_report_header(config):
    return [
        f"toolchain absent: {name}: {what}"
        for name, (ok, what) in toolchains().items()
        if not ok
    ]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if (
        rep.outcome == "failed"
        and call.excinfo is not None
        and not hasattr(rep, "wasxfail")
    ):
        name = absent_toolchain(call.excinfo.value)
        if name:
            rep.outcome = _ABSENT
            rep.toolchain = name


def pytest_report_teststatus(report):
    if report.outcome == _ABSENT:
        return _ABSENT, "T", "TOOLCHAIN-ABSENT"
    return None


def pytest_terminal_summary(terminalreporter):
    rows = terminalreporter.stats.get(_ABSENT, [])
    by: dict = {}
    for r in rows:
        terminalreporter.write_line(f"TOOLCHAIN-ABSENT {r.nodeid} - {r.toolchain}")
        by[r.toolchain] = by.get(r.toolchain, 0) + 1
    terminalreporter.write_line(
        f"{len(rows)} {_ABSENT}"
        + (
            " (" + ", ".join(f"{k}={v}" for k, v in sorted(by.items())) + ")"
            if by
            else ""
        )
    )
