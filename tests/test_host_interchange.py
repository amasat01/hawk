# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The interchanged fused-step host loop moves no bit.

A fused-step kernel's host TU (``steps=K`` or ``"auto"``) runs its fused
side as tiles of samples advanced together, trip by trip, with the carried
values in lane arrays (:func:`aether.wings.cpu.host.interchange`); the SAME TU built
with ``-DHAWK_HOST_INTERCHANGE=0`` runs the plain per-sample fused loop it
replaced. What is pinned:

* **Bit identity.** The RK4 oscillator (automatic and ``steps=16``) and the
  RK7(8) attempt kernel (a ``Vector[6]`` carry beside four scalars, a
  per-sample final time), built both ways and launched with the same words
  over random stop steps, leave every plane, the mask and the counter
  byte-equal after EVERY launch: for N below one tile, N not a multiple of
  the tile, several team tiles, an all-finished batch and a batch that never
  finishes. The words include 1 (the single step's branch), 0, a negative
  and an out-of-range word.
* **The chunks.** The trips run per chunk of one or two vector registers of
  lanes, on the chunk's own arrays: the same identity holds for N around
  the chunk and tile sizes with lanes finishing at different trips inside a
  chunk, and the emitted trip loop touches no lane array of the tile.
* **Non-vacuity.** The default build exports its tile (``<name>_host_tile``
  > 0) and the macro-off build exports 0, so the two runs above really are
  the two shapes; the interchanged TU carries the tile loop.
* **Same source on the device.** The device TU carries none of it.
* **Who keeps today's path, and why.** A kernel with a cross-sample write
  (its iterations are not independent, so its lanes cannot advance together;
  one that only reads lookup planes is as independent as a sample-local one), a step whose head holds a second lowered ``for`` (the
  interchange cuts at ONE loop), and an active-set kind (its tile is a
  gathered map, not a contiguous run) keep the per-sample loop.
* **The tile rule.** :func:`aether.wings.cpu.host.host_tile_rule` is a pure function
  of its recorded inputs: L1d share, the L2 fallback, whole lane blocks, the
  ``[64, 1024]`` clamp, ``k``; :func:`aether.wings.cpu.host.machine_caches` reads the
  cache facts of the spec and falls back when it has none (the probe itself is the cpu backend's ``host_caches``).

Every build here pins the EXACT ``native`` host profile (FMA contraction
off): the two loop shapes are compared bit for bit, and the default fast
profile contracts ``a*b + c`` into FMAs, which leaves each shape within its
ULP bound but makes the comparison depend on how the compiler happened to
fuse each shape.
"""

from __future__ import annotations

import ctypes
import platform
import re

import numpy as np
import pytest
from _planted import build_planted
from conftest import sidecar_of

import hawk
from hawk import Index, Mutable, Param, Scalar, Table, Terminated, Vector
from hawk import math as m
from hawk.artifact import build_bundle
from hawk.ext import Guard, Kind

#: The macro-off build: the plain per-sample fused loop of the SAME TU.
PLAIN = ("HAWK_HOST_INTERCHANGE=0",)
#: Pinned on (the default for every step): these rows compare the two shapes themselves.
INTERCHANGED = ("HAWK_HOST_INTERCHANGE=1",)
#: The bit-identical host profile every build here pins (module docstring).
EXACT = "native"
DT = 0.01


# --------------------------------------------------------------------------- #
# The kernels (copied here, never imported from a benchmark)
# --------------------------------------------------------------------------- #
@hawk.kernel
def oscillator(omega: Scalar, zeta: Scalar, nstop: Scalar, dt: Param,
               terminated: Terminated, x: Mutable[Scalar], v: Mutable[Scalar],
               k: Mutable[Scalar]):
    """One RK4 step of a damped oscillator; finishes at its own stop step."""
    x0 = x
    v0 = v
    w2 = -(omega * omega)
    c = 2.0 * zeta * omega
    h2 = 0.5 * dt
    h6 = dt * 0.16666666666666666
    a1 = w2 * x0 - c * v0
    v2 = v0 + h2 * a1
    a2 = w2 * (x0 + h2 * v0) - c * v2
    v3 = v0 + h2 * a2
    a3 = w2 * (x0 + h2 * v2) - c * v3
    v4 = v0 + dt * a3
    a4 = w2 * (x0 + dt * v3) - c * v4
    x = x0 + h6 * (v0 + 2.0 * v2 + 2.0 * v3 + v4)
    v = v0 + h6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
    kn = k + 1.0
    k = kn
    terminated = kn >= nstop


oscillator_x16 = hawk.steps(oscillator, 16)

# RKF7(8) (Fehlberg's tableau): c, the lower-triangular a, the 8th-order weights b
# and the error weights be.
RK_A = (
    (2. / 27,),
    (1. / 36, 1. / 12),
    (1. / 24, 0, 1. / 8),
    (5. / 12, 0, -25. / 16, 25. / 16),
    (1. / 20, 0, 0, 1. / 4, 1. / 5),
    (-25. / 108, 0, 0, 125. / 108, -65. / 27, 125. / 54),
    (31. / 300, 0, 0, 0, 61. / 225, -2. / 9, 13. / 900),
    (2.0, 0, 0, -53. / 6, 704. / 45, -107. / 9, 67. / 90, 3.0),
    (-91. / 108, 0, 0, 23. / 108, -976. / 135, 311. / 54, -19. / 60, 17. / 6, -1. / 12),
    (2383. / 4100, 0, 0, -341. / 164, 4496. / 1025, -301. / 82, 2133. / 4100,
     45. / 82, 45. / 164, 18. / 41),
    (3. / 205, 0, 0, 0, 0, -6. / 41, -3. / 205, -3. / 41, 3. / 41, 6. / 41, 0),
    (-1777. / 4100, 0, 0, -341. / 164, 4496. / 1025, -289. / 82, 2193. / 4100,
     51. / 82, 33. / 164, 12. / 41, 0, 1.0),
)
RK_B = (0, 0, 0, 0, 0, 34. / 105, 9. / 35, 9. / 35, 9. / 280, 9. / 280, 0,
        41. / 840, 41. / 840)
RK_BE = (41. / 840, 0, 0, 0, 0, 0, 0, 0, 0, 0, 41. / 840, -41. / 840, -41. / 840)
TOL, SAFETY, MIN_SCALE, MAX_SCALE = 1e-10, 0.9, 0.2, 5.0
EXP_REJECT, EXP_ACCEPT = -1.0 / 8.0, -1.0 / 9.0


def _sum(terms):
    total = terms[0]
    for t in terms[1:]:
        total = total + t
    return total


def _rhs(s):
    x, y, z = s[0], s[1], s[2]
    r2 = x * x + y * y + z * z
    ir3 = 1.0 / (r2 * m.sqrt(r2))
    return [s[3], s[4], s[5], -x * ir3, -y * ir3, -z * ir3]


def _stages(s0, h):
    k = [_rhs(s0)]
    for row in RK_A:
        k.append(_rhs([s0[d] + h * _sum([a * kj[d] for a, kj in zip(row, k) if a != 0])
                       for d in range(6)]))
    s8 = [s0[d] + h * _sum([b * ks[d] for b, ks in zip(RK_B, k) if b != 0])
          for d in range(6)]
    err = [h * _sum([e * ks[d] for e, ks in zip(RK_BE, k) if e != 0]) for d in range(6)]
    return s8, err


def _error_ratio(s0, s8, err):
    """The mixed max-norm of the error."""
    ratio = abs(err[0]) / (TOL + TOL * m.max(abs(s8[0]), abs(s0[0])))
    for d in range(1, 6):
        r = abs(err[d]) / (TOL + TOL * m.max(abs(s8[d]), abs(s0[d])))
        ratio = m.max(ratio, r)
    return ratio


@hawk.kernel
def rkf78_attempt(t_final: Scalar, terminated: Terminated, s: Mutable[Vector[6]],
                  t: Mutable[Scalar], h: Mutable[Scalar], n_acc: Mutable[Scalar],
                  n_rej: Mutable[Scalar]):
    """One adaptive RKF7(8) attempt; finishes at its own final time."""
    s0 = s
    t0 = t
    last = h >= t_final - t0
    step = m.where(last, t_final - t0, h)
    s8, err = _stages(s0, step)
    ratio = _error_ratio(s0, s8, err)
    accept = ratio < 1.0
    expo = m.where(accept, EXP_ACCEPT, EXP_REJECT)
    h = step * m.min(MAX_SCALE, m.max(MIN_SCALE, SAFETY * ratio ** expo))
    s = m.where(accept, m.vec(s8), s0)
    t1 = m.where(accept, m.where(last, t_final, t0 + step), t0)
    t = t1
    n_acc = n_acc + m.where(accept, 1.0, 0.0)
    n_rej = n_rej + m.where(accept, 0.0, 1.0)
    terminated = t1 >= t_final


KERNELS = {"oscillator": oscillator, "oscillator_x16": oscillator_x16,
           "rkf78_attempt": rkf78_attempt}


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    """``{"interchanged"|"plain": Bundle}``: the same kernels, the two builds."""
    cache = str(tmp_path_factory.mktemp("interchange_cache"))
    kernels = list(KERNELS.values())
    return {
        "interchanged": build_bundle(kernels, tmp_path_factory.mktemp("ic_on"),
                                     targets=("host",), cache_dir=cache,
                                     defines=INTERCHANGED, options={"host.profile": EXACT}),
        "plain": build_bundle(kernels, tmp_path_factory.mktemp("ic_off"),
                              targets=("host",), cache_dir=cache, defines=PLAIN,
                              options={"host.profile": EXACT}),
    }


def _exported_tile(bundle, name) -> int:
    lib = ctypes.CDLL(str(bundle.directory / f"{name}.so"))
    return ctypes.c_int64.in_dll(lib, f"{name}_host_tile").value


# --------------------------------------------------------------------------- #
# Bit identity
# --------------------------------------------------------------------------- #
def _planes(name, n, case, seed):
    rng = np.random.default_rng([seed, n])
    term = np.zeros(n, dtype=bool) if case != "all_finished" else np.ones(n, dtype=bool)
    if name.startswith("oscillator"):
        stop = rng.integers(1, 300, n).astype(float)
        if case == "never":
            stop[:] = 1e9
        return {"omega": rng.uniform(1.0, 10.0, n), "zeta": rng.uniform(0.01, 0.2, n),
                "nstop": stop, "x": rng.uniform(-1, 1, n), "v": rng.uniform(-1, 1, n),
                "k": np.zeros(n), "terminated": term}
    e = rng.uniform(0.0, 0.7, n)
    s = np.zeros((6, n))
    s[0] = 1.0 - e
    s[4] = np.sqrt((1.0 + e) / (1.0 - e))
    t_final = rng.uniform(0.05, 2.0, n) if case != "never" else np.full(n, 1e9)
    return {"t_final": t_final, "s": s, "t": np.zeros(n), "h": np.full(n, 0.01),
            "n_acc": np.zeros(n), "n_rej": np.zeros(n), "terminated": term}


def _launches(bundle, name, planes, words):
    """Launch ``name`` with each word of ``words``; the planes, mask and
    counter after every launch."""
    sidecar = sidecar_of(bundle, name)
    planes = {key: value.copy() for key, value in planes.items()}
    counter = np.zeros(1, dtype=np.uint32)
    counter[0] = np.count_nonzero(planes["terminated"])
    extra = {}
    auto = sidecar["finish"]["steps"] == "auto"
    if auto:
        extra["fused_steps"] = np.zeros(1, dtype=np.int64)
    names = {n for _, n in sidecar["arg_spec"]}
    kw = {p: v for p, v in (("dt", DT), ("g", 0.3), ("goal", 100.0)) if p in names}
    bound = hawk.plan(hawk.load(bundle.directory, name)).bind(
        finished_count=counter, **kw, **planes, **extra)
    snaps = []
    for word in words:
        if auto:
            extra["fused_steps"][0] = word
        bound.launch()
        snaps.append({**{key: value.copy() for key, value in planes.items()},
                      "counter": counter.copy()})
    return snaps


#: The words driven: the bound, then a mix (one step, odd remainders, 0, a
#: negative and an out-of-range word, clamped by the kernel), then the bound.
WORDS = (64, 64, 1, 3, 64, 7, 0, -5, 100, 2, 33) + (64,) * 6


@pytest.mark.parametrize("name", list(KERNELS))
@pytest.mark.parametrize("n,case", [(1, "spread"), (37, "spread"), (200, "spread"),
                                    (1001, "spread"), (300, "all_finished"),
                                    (300, "never")])

def test_interchanged_and_plain_are_byte_identical(shapes, name, n, case):
    planes = _planes(name, n, case, seed=20261004)
    words = WORDS if name != "oscillator_x16" else (1,) * 20
    got = _launches(shapes["interchanged"], name, planes, words)
    want = _launches(shapes["plain"], name, planes, words)
    for launch, (a, b) in enumerate(zip(got, want)):
        for key in b:
            assert a[key].tobytes() == b[key].tobytes(), (
                f"{name} n={n} {case}: {key} differs after launch {launch} "
                f"(word {words[launch]})")
    last = want[-1]
    if case == "spread":
        assert last["terminated"].all(), "the run must reach every sample's stop"
    if case == "all_finished":
        for key, value in planes.items():
            assert last[key].tobytes() == value.tobytes(), key
    if case == "never":
        assert not last["terminated"].any() and int(last["counter"][0]) == 0


def _mixed(name, n, seed):
    """Early termination mixed lane by lane: a quarter of the samples
    finished before the first launch, stops of one and two steps beside
    long and never-reached ones, so a chunk holds live, finishing and
    finished lanes at once and the words' caps cut the rest."""
    rng = np.random.default_rng([seed, n, 7])
    planes = _planes(name, n, "spread", seed)
    planes["terminated"] = rng.random(n) < 0.25
    if name.startswith("oscillator"):
        planes["nstop"] = rng.choice([1.0, 2.0, 5.0, 40.0, 300.0, 1e9], n)
    else:
        planes["t_final"] = rng.choice([1e-3, 0.02, 0.5, 2.0, 1e9], n)
    # whatever the draw: the first sample is capped, the last one finishes
    key, never, soon = (("nstop", 1e9, 2.0) if name.startswith("oscillator")
                        else ("t_final", 1e9, 1e-3))
    planes[key][0], planes[key][-1] = never, soon
    planes["terminated"][0] = planes["terminated"][-1] = False
    return planes


#: Sample counts around the chunk (8 or 16 lanes under AVX-512, 4 or 8 under
#: AVX, 2 or 4 otherwise) and the tile's boundaries: below one chunk, one
#: chunk exactly, one chunk +- 1, several chunks +- 1, a tile +- 1.
CHUNK_COUNTS = (3, 7, 8, 9, 15, 16, 17, 31, 33, 127, 129)


@pytest.mark.parametrize("name", list(KERNELS))
@pytest.mark.parametrize("n", CHUNK_COUNTS)
def test_chunk_boundaries_and_mixed_termination_are_byte_identical(shapes, name, n):
    """The chunked trips against the plain fused loop, after every launch:
    N around the chunk and tile sizes, lanes finishing at different trips
    inside one chunk (and some finished before the run), and words that cap
    a launch below a lane's own stop (the per-sample step cap)."""
    planes = _mixed(name, n, seed=20261005)
    words = WORDS if name != "oscillator_x16" else (1,) * 20
    got = _launches(shapes["interchanged"], name, planes, words)
    want = _launches(shapes["plain"], name, planes, words)
    for launch, (a, b) in enumerate(zip(got, want)):
        for key in b:
            assert a[key].tobytes() == b[key].tobytes(), (
                f"{name} n={n}: {key} differs after launch {launch} "
                f"(word {words[launch]})")
    last = want[-1]
    done = last["terminated"]
    assert done.any() and not done.all(), "the batch mixes finished and capped samples"


def test_the_interchanged_tu_stays_serial(shapes):
    text = (shapes["interchanged"].directory / "oscillator.cpp").read_text()
    assert "#pragma omp" not in text, "the TU stays serial: threading is eagle's"


def _refill(text: str) -> str:
    """The interchanged build's refill block: between the trip's live reduction and its exit."""
    start = text.index("if (hawk_idle != 0 && hawk_next < hawk_nlive) {")
    return text[start:text.index("if (hawk_live == 0) break;", start)]




# --------------------------------------------------------------------------- #
# Who keeps today's path
# --------------------------------------------------------------------------- #
@hawk.kernel
def gathered(table: Table[Scalar], where: Index, nstop: Scalar, terminated: Terminated,
             y: Mutable[Scalar], k: Mutable[Scalar]):
    """Not ``sample_local``: a cross-sample read."""
    y = y + table.at(where)
    kn = k + 1.0
    k = kn
    terminated = kn >= nstop


@hawk.kernel
def head_loop(x: Scalar, g: Param, nstop: Scalar, terminated: Terminated,
              y: Mutable[Scalar], k: Mutable[Scalar]):
    """A second lowered ``for`` beside the fused loop (it reads no carry, so
    it runs once before it)."""
    acc = x
    for j in range(4):
        acc = acc + g * m.sin(acc + j)
    y = y + acc
    kn = k + 1.0
    k = kn
    terminated = kn >= nstop


ACTIVE = Kind("interchange_active", guard=Guard(active_set=True))


@pytest.mark.parametrize("n", [1, 37, 200, 1001])
def test_a_loop_beside_the_fused_loop_interchanges_both_byte_identically(
        tmp_path_factory, n):
    """``head_loop``: the fused step loop (a runtime trip count per lane, the
    word) and the 4-trip loop before it, both interchanged, against the
    macro-off build, after every launch of the words."""
    cache = str(tmp_path_factory.mktemp("head_loop_cache"))
    built = {shape: build_bundle([head_loop], tmp_path_factory.mktemp(shape),
                                 targets=("host",), cache_dir=cache, defines=defines,
                                 options={"host.profile": EXACT})
             for shape, defines in (("interchanged", INTERCHANGED), ("plain", PLAIN))}
    rng = np.random.default_rng([20261013, n])
    planes = {"x": rng.uniform(-1, 1, n), "nstop": rng.integers(1, 200, n).astype(float),
              "y": np.zeros(n), "k": np.zeros(n), "terminated": rng.random(n) < 0.2}
    got = _launches(built["interchanged"], "head_loop", planes, WORDS)
    want = _launches(built["plain"], "head_loop", planes, WORDS)
    for launch, (a, b) in enumerate(zip(got, want)):
        for key in b:
            assert a[key].tobytes() == b[key].tobytes(), (key, launch)
    assert want[-1]["terminated"].all() and want[-1]["y"].any()


# --------------------------------------------------------------------------- #
# The tile rule
# --------------------------------------------------------------------------- #








_COUNTED = 'extern "C" long long hawk_lane_trips = 0;\n'
#: Where a lane-trip is counted: just before the unit's live flag of a chunk trip is set, once per trip.
_TRIP_MARKER = "    std::int64_t hawk_live = 0;"


def _counting(text: str) -> str:
    """``text`` of a unit with a counter of lane-trips added: ``hawk_w`` lanes per chunk trip."""
    assert text.count(_TRIP_MARKER) == 1
    bump = "    __atomic_fetch_add(&hawk_lane_trips, (long long)hawk_w, __ATOMIC_RELAXED);\n"
    return _COUNTED + text.replace(_TRIP_MARKER, bump + _TRIP_MARKER)


def _trips(bundle, name, planes, words):
    """What every launch of ``words`` leaves in the planes, and the counter of lane-trips the unit ran in all."""
    library = ctypes.CDLL(str(bundle.directory / f"{name}.so"))
    return _launches(bundle, name, planes, words), ctypes.c_longlong.in_dll(library, "hawk_lane_trips")


def _assert_same_bytes(got, want):
    """Every plane, the mask and the counter equal byte for byte after every launch."""
    assert len(got) == len(want)
    for launch, (a, b) in enumerate(zip(got, want)):
        for key in b:
            assert a[key].tobytes() == b[key].tobytes(), (key, launch)


@pytest.mark.parametrize("profile", ["native", None])
def test_compaction_runs_fewer_lane_trips_with_the_same_bytes(tmp_path, monkeypatch, profile):
    """Live-lane compaction against the same unit with the identity permutation: lanes of very different lengths,
    a few trips per launch, give the same planes, bit for bit, in fewer lane-trips (a counter the unit bumps per chunk
    trip, no timing)."""
    kernel = KERNELS["rkf78_attempt"]
    live = "if (hawk_on[hawk_t] != 0.0) hawk_perm[hawk_nlive++] = hawk_t;"
    dead = "if (hawk_on[hawk_t] == 0.0) hawk_perm[hawk_o++] = hawk_t;"

    def identity(text):
        assert text.count(live) == text.count(dead) == 1
        return text.replace(live, "hawk_perm[hawk_nlive++] = hawk_t;").replace(dead, "{}")

    planes = _planes("rkf78_attempt", 200, "spread", seed=20261004)
    # lanes of very different lengths: every 7th sample ends at once, a few run long
    planes["t_final"][::7] = 1e-3
    planes["t_final"][3::50] = 4.0
    runs = {}
    for tag, edit in (("compact", _counting), ("identity", lambda text: _counting(identity(text)))):
        built = build_planted(monkeypatch, [kernel], tmp_path / tag, edit, cache_dir=str(tmp_path / f"cache_{tag}"),
                              defines=INTERCHANGED, options={"host.profile": profile})
        runs[tag] = _trips(built, kernel.name, planes, (4,) * 40)
    _assert_same_bytes(runs["compact"][0], runs["identity"][0])
    assert runs["compact"][0][-1]["terminated"].all()
    assert 0 < runs["compact"][1].value < runs["identity"][1].value


@pytest.mark.skipif(platform.machine() not in ("arm64", "aarch64"), reason="the lanes are sorted on aarch64 only")
@pytest.mark.parametrize("profile,nan", [("native", False), (None, False), ("native", True)])
def test_packing_runs_fewer_lane_trips_with_the_same_bytes(tmp_path, monkeypatch, profile, nan):
    """The sorted lanes against the same unit in plain compacted order: lanes of very different lengths give the same
    planes, bit for bit, in fewer lane-trips."""
    kernel = hawk.steps(ramp, 16)
    sort = re.compile(r"    std::sort\(hawk_perm.*?\}\);\n", re.S)

    def plain(text):
        assert sort.search(text) is not None
        return sort.sub("", text, count=1)

    rng = np.random.default_rng(20261109)
    n = 300
    planes = {"rate": rng.choice([1.0, 2.0, 10.0, 50.0], n), "x": np.zeros(n),
              "terminated": np.zeros(n, dtype=bool)}
    if nan:     # diverged lanes: a NaN carry must sort last without faulting, the planes unchanged
        planes["x"][::5] = np.nan
    runs = {}
    for tag, edit in (("sorted", _counting), ("plain", lambda text: _counting(plain(text)))):
        built = build_planted(monkeypatch, [kernel], tmp_path / tag, edit, cache_dir=str(tmp_path / f"cache_{tag}"),
                              defines=INTERCHANGED, options={"host.profile": profile})
        runs[tag] = _trips(built, kernel.name, planes, (1,) * 8)
    _assert_same_bytes(runs["sorted"][0], runs["plain"][0])
    last = runs["sorted"][0][-1]
    assert nan or last["terminated"].all()
    assert not nan or np.isnan(last["x"][::5]).all()
    assert 0 < runs["sorted"][1].value <= runs["plain"][1].value
    assert nan or runs["sorted"][1].value < runs["plain"][1].value
@hawk.kernel
def ramp(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    """Rises by its own rate each step; finishes once it reaches the shared goal."""
    xn = x + rate
    x = xn
    terminated = xn >= goal


@hawk.kernel
def fall(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    """The same, falling to the shared goal: the reversed bound."""
    xn = x - rate
    x = xn
    terminated = xn <= goal


@hawk.kernel
def ramp_or_cap(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    """An exit that is not one comparison of a carry against a bound."""
    xn = x + rate
    x = xn
    terminated = (xn >= goal) | (rate < 0.0)


@hawk.kernel
def ramp_to_plane(rate: Scalar, lim: Scalar, terminated: Terminated, x: Mutable[Scalar]):
    """The bound differs per sample: no single order of lanes follows from it."""
    xn = x + rate
    x = xn
    terminated = xn >= lim




