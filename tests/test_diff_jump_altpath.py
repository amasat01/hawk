# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""``jump=`` through a branch that decides a future: the alternate path.

A switched value that reaches another comparison, a ``break`` or a nonlinear op
is differentiated by simulating the other side of one drawn switch
(:mod:`hawk.diff.altpath`). Rows, on the host:

* **Truth.** The mean tangent over many samples sits within four standard errors
  of the exact derivative of a counting game (``gate``, ``mult``, ``chain``), of
  ``exp(5 y)``, and of the likelihood-ratio derivative of a slab transport with
  a ``break`` (same samples).
* **Seed.** One ``jump_seed`` gives the same bits twice; a sample with fewer than
  two switching instances does not depend on it, and a sample with none is the
  plain piecewise tangent.
* **Off.** A plan whose switched value only reaches the outputs affinely is not
  engaged and takes no seed.
"""

from __future__ import annotations

import re

import numpy as np
from conftest import declared
import pytest

import hawk
import hawk.math as m
from hawk.artifact import emit_source
from hawk import Index, Kernel, Mutable, Param, Scalar, Terminated, Vector, kernel
from hawk.diff import jvp, step_vjp, vjp
from hawk.ext import DATA_ONLY, KernelKind

H, S, STEPS, SAMPLES, Z = 0.01, 0.3, 6, 400_000, 4.0
W = np.sqrt(5.0) * H


@kernel(jump=H)
def gate(u: Vector[6], s: Param, tally: Mutable[Scalar], alive_out: Mutable[Scalar]):
    alive = 1.0
    c = 0.0
    for i in range(6):
        if alive > 0.5:
            if u[i] < s:
                alive = 0.0
            else:
                c = c + 1.0
    tally = c
    alive_out = alive


@kernel(jump=H)
def mult(u: Vector[6], s: Param, tally: Mutable[Scalar], alive_out: Mutable[Scalar]):
    alive = 1.0
    c = 0.0
    for i in range(6):
        stay = 1.0
        if u[i] < s:
            stay = 0.0
        alive = alive * stay
        c = c + alive
    tally = c
    alive_out = alive


@kernel(jump=H)
def chain(u: Vector[6], s: Param, tally: Mutable[Scalar], alive_out: Mutable[Scalar]):
    y = 0.0
    if u[0] < s:
        y = 1.0
    z = 0.0
    if y > 0.5:
        z = 1.0
    tally = z
    alive_out = y


@kernel(jump=H)
def blow(u: Vector[6], s: Param, tally: Mutable[Scalar], alive_out: Mutable[Scalar]):
    y = 0.0
    if u[0] < s:
        y = 1.0
    tally = m.exp(5.0 * y)
    alive_out = y


@kernel(jump=H)
def affine(u: Vector[6], s: Param, tally: Mutable[Scalar], alive_out: Mutable[Scalar]):
    y = 0.0
    if u[0] < s:
        y = 1.0
    tally = 3.0 * y
    alive_out = y


Q = 1.0 - S
EXACT = (-sum(k * Q ** (k - 1) for k in range(1, STEPS + 1)), -STEPS * Q ** (STEPS - 1))
TRUTH = {"gate": EXACT, "mult": EXACT, "chain": (1.0, 1.0), "blow": (np.e ** 5 - 1.0, 1.0)}
KERNELS = {"gate": gate, "mult": mult, "chain": chain, "blow": blow}


@pytest.fixture(scope="module")
def samples():
    return np.ascontiguousarray(np.random.default_rng(1).uniform(0.0, 1.0, (STEPS, SAMPLES)))


@pytest.fixture(scope="module")
def tangent(tmp_path_factory, cache_dir, samples):
    root = tmp_path_factory.mktemp("altpath")
    built: dict = {}

    def run(primal, seed=0):
        if primal.name not in built:
            d = root / primal.name
            d.mkdir()
            hawk.build([primal, Kernel("g", jvp(primal, wrt=("s",)))], d, targets=("host",),
                       cache_dir=cache_dir)
            built[primal.name] = hawk.load(d, "g")
        out = {k: np.zeros(SAMPLES) for k in ("dot_tally", "dot_alive_out")}
        extra = {} if primal is affine or seed is None else {"jump_seed": seed}
        hawk.run(built[primal.name], u=samples, s=S, dot_s=1.0, **extra, **out, n_samples=SAMPLES)
        return out["dot_tally"], out["dot_alive_out"]

    return run


def _within(values, truth):
    se = values.std() / np.sqrt(values.size)
    assert abs(values.mean() - truth) < Z * se, (values.mean(), truth, se)


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_the_mean_tangent_is_the_derivative_of_the_game(tangent, name):
    tally, alive = tangent(KERNELS[name])
    _within(tally, TRUTH[name][0])
    _within(alive, TRUTH[name][1])


def test_the_seed_fixes_the_bits_and_only_multi_event_samples_see_it(tangent, samples):
    a, _ = tangent(KERNELS["gate"], seed=0)
    again, _ = tangent(KERNELS["gate"], seed=0)
    other, _ = tangent(KERNELS["gate"], seed=1)
    assert np.array_equal(a, again)
    events = (np.abs(samples - S) < W).sum(axis=0)
    assert np.array_equal(a[events < 2], other[events < 2])
    assert (a[events >= 2] != other[events >= 2]).any()


def test_a_sample_with_no_switch_in_reach_is_the_plain_tangent(tangent, samples, tmp_path, cache_dir):
    d = tmp_path / "plain"
    d.mkdir()

    @kernel
    def gate_off(u: Vector[6], s: Param, tally: Mutable[Scalar], alive_out: Mutable[Scalar]):
        alive = 1.0
        c = 0.0
        for i in range(6):
            if alive > 0.5:
                if u[i] < s:
                    alive = 0.0
                else:
                    c = c + 1.0
        tally = c
        alive_out = alive

    hawk.build([gate_off, Kernel("g", jvp(gate_off, wrt=("s",)))], d, targets=("host",), cache_dir=cache_dir)
    out = {k: np.zeros(SAMPLES) for k in ("dot_tally", "dot_alive_out")}
    loaded = hawk.load(d, "g")
    hawk.run(loaded, **declared(loaded, {"u": samples, "s": S, "dot_s": 1.0}), **out, n_samples=SAMPLES)
    quiet = (np.abs(samples - S) < W).sum(axis=0) == 0
    got, _ = tangent(KERNELS["gate"])
    assert quiet.sum() > SAMPLES // 2 and np.array_equal(got[quiet], out["dot_tally"][quiet])


def test_the_default_seed_is_zero(tangent):
    bare, _ = tangent(KERNELS["gate"], seed=None)
    zero, _ = tangent(KERNELS["gate"], seed=0)
    assert np.array_equal(bare, zero)


@pytest.mark.parametrize("name", ("gate", "chain"))
def test_the_reverse_is_the_transpose_of_the_forward(tmp_path, cache_dir, samples, name):
    primal, n = KERNELS[name], 50_000
    u = np.ascontiguousarray(samples[:, :n])
    hawk.build([primal, Kernel("j", jvp(primal, wrt=("s",))), Kernel("v", vjp(primal, wrt=("s",)))],
               tmp_path, targets=("host",), cache_dir=cache_dir)
    rng = np.random.default_rng(5)
    vt, va = rng.normal(size=n), rng.normal(size=n)
    dt, da, bs = np.zeros(n), np.zeros(n), np.zeros(n)
    hawk.run(hawk.load(tmp_path, "j"), u=u, s=S, dot_s=1.0, jump_seed=3, dot_tally=dt,
             dot_alive_out=da, n_samples=n)
    hawk.run(hawk.load(tmp_path, "v"), u=u, s=S, jump_seed=3, bar_tally=vt, bar_alive_out=va,
             bar_s=bs, n_samples=n)
    want = vt * dt + va * da
    assert (want != 0).sum() > 100
    np.testing.assert_allclose(bs, want, rtol=1e-12, atol=1e-12 * np.abs(want).max())


def test_an_affine_switch_is_not_engaged_and_takes_no_seed():
    d = jvp(affine, wrt=("s",))
    assert d.jump["rule"] == "fixed" and "engaged" not in d.jump
    assert jvp(chain, wrt=("s",)).jump["rule"] == "altpath_v1"
    assert jvp(chain, wrt=("s",)).jump["seed_param"] == "jump_seed"


class Slab(KernelKind, slug="slab_alt"):
    seed: Index
    width: Scalar
    c: Param
    sigma_t: Param
    sigma_ref: Param
    guard = DATA_ONLY


def _history(**kw):
    @Slab(**kw)
    def history(seed, width, c, sigma_t, sigma_ref,
                through: Mutable[Scalar], back: Mutable[Scalar], tally: Mutable[Scalar]):
        x = 0.0
        mu = 1.0
        alive = 1.0
        log_w = 0.0
        through = 0.0
        back = 0.0
        fate = 0.0
        s = 0.0
        x_new = 0.0
        dist = 0.0
        for i in range(120):
            if alive < 0.5:
                break
            s = m.random.exponential(seed, 3 * i, sigma_ref)
            x_new = x + mu * s
            if x_new > width:
                dist = (width - x) / mu
                log_w = log_w - (sigma_t - sigma_ref) * dist
                through = m.exp(log_w)
                fate = 1.0
                alive = 0.0
            elif x_new < 0.0:
                dist = x / (-mu)
                log_w = log_w - (sigma_t - sigma_ref) * dist
                back = m.exp(log_w)
                fate = 2.0
                alive = 0.0
            else:
                x = x_new
                log_w = log_w + m.log(sigma_t / sigma_ref) - (sigma_t - sigma_ref) * s
                if m.random.uniform(seed, 3 * i + 1) < c:
                    mu = m.random.uniform(seed, 3 * i + 2, -1.0, 1.0)
                else:
                    alive = 0.0
        hawk.scatter(tally)[m.index(fate, 3)] += through + back
    return history


def test_a_slab_with_a_break_matches_the_likelihood_ratio(tmp_path, cache_dir):
    n, runs = 80_000, 20
    both, plain = _history(jump=H), _history()
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
    hawk.build([both, Kernel("alt", jvp(both, wrt=("sigma_t", "sigma_ref")))], tmp_path / "a",
               targets=("host",), cache_dir=cache_dir)
    hawk.build([plain, Kernel("lr", jvp(plain, wrt=("sigma_t",)))], tmp_path / "b",
               targets=("host",), cache_dir=cache_dir)
    alt, lr = hawk.load(tmp_path / "a", "alt"), hawk.load(tmp_path / "b", "lr")
    per_run = {"through": [], "back": [], "bins": []}
    for r in range(runs):
        common = dict(seed=np.arange(n, dtype=np.int32) + r * n, width=np.full(n, 1.0), c=0.7,
                      sigma_t=1.0, sigma_ref=1.0, n_samples=n)
        got = {k: np.zeros(n) for k in ("dot_through", "dot_back")}
        ref = {k: np.zeros(n) for k in ("dot_through", "dot_back")}
        bins_alt, bins_lr = np.zeros(3), np.zeros(3)
        hawk.run(alt, dot_sigma_t=1.0, dot_sigma_ref=1.0, dot_tally=bins_alt,
                 **got, **common)
        hawk.run(lr, dot_sigma_t=1.0, dot_tally=bins_lr, **ref, **common)
        per_run["through"].append(got["dot_through"].mean() - ref["dot_through"].mean())
        per_run["back"].append(got["dot_back"].mean() - ref["dot_back"].mean())
        per_run["bins"].append((bins_alt - bins_lr) / n)
    for k in ("through", "back"):
        gap = np.array(per_run[k])
        assert abs(gap.mean()) < Z * gap.std() / np.sqrt(runs), (k, gap.mean())
    gap = np.array(per_run["bins"])             # the keyed tally, per bin
    assert (np.abs(gap.mean(axis=0)) <= Z * gap.std(axis=0) / np.sqrt(runs)).all(), gap.mean(axis=0)


def test_the_slab_reverse_is_the_transpose_of_the_forward(tmp_path, cache_dir):
    n, wrt = 20_000, ("sigma_t", "sigma_ref")
    history = _history(jump=H)
    # the primal scatters and its reverse gathers: two units, the reverse tagged
    # with the unit its primal lives in
    for sub, derived in (("j", jvp(history, wrt=wrt)),
                         ("v", vjp(history, wrt=wrt))):
        (tmp_path / sub).mkdir()
        hawk.build([history, Kernel(sub, derived)] if sub == "j" else [Kernel(sub, derived)],
                   tmp_path / sub, targets=("host",), cache_dir=cache_dir)
    common = dict(seed=np.arange(n, dtype=np.int32), width=np.full(n, 1.0), c=0.7,
                  sigma_t=1.0, sigma_ref=1.0, n_samples=n)
    rng = np.random.default_rng(3)
    vt, vb = rng.normal(size=n), rng.normal(size=n)
    dt, db = np.zeros(n), np.zeros(n)
    hawk.run(hawk.load(tmp_path / "j", "j"), dot_sigma_t=1.0, dot_sigma_ref=1.0, dot_through=dt,
             dot_back=db, dot_tally=np.zeros(3), **common)
    bar_t, bar_r = np.zeros(n), np.zeros(n)
    hawk.run(hawk.load(tmp_path / "v", "v"), bar_through=vt, bar_back=vb, bar_tally=np.zeros(3), bar_tally_c=np.zeros(3),
             bar_sigma_t=bar_t, bar_sigma_ref=bar_r, **common)
    want = vt * dt + vb * db
    assert np.abs(want).max() > 0
    np.testing.assert_allclose(bar_t + bar_r, want, rtol=1e-9, atol=1e-9 * np.abs(want).max())


def test_the_alternate_path_is_refused_across_launches():
    @kernel(jump=H, steps=1)
    def step(u: Scalar, s: Param, terminated: Terminated, y: Mutable[Scalar]):
        a = 0.0
        if u < s:
            a = 1.0
        y = y + m.exp(a)
        terminated = y > 100.0

    with pytest.raises(hawk.HawkError, match="across launches"):
        step_vjp(step)


#: sha256 of the host source of each derivative below, as a consumer compiles the unit alone (the host arms only, an entry that
#: takes the scratch argument, rows kept as arrays of the function when they fit 32 KiB, each local of inferred type written
#: through the bounded helper), with every bound the writer models from the machine's vector width written as N (see
#: ``_machine_free``). The kernels whose switched value reaches the outputs only affinely keep the plain rule.
PINNED = {
    "k_lt/jvp": "d29a26fc2f5b91ab5c2548ad5cad154d4e22f677501a6a41c2b6f1b312ac4e7c",
    "k_lt/vjp": "1b831c531ee48a343e80604fb79154959c46e4fb804d760c6f3fe0d462c1ac05",
    "k_le/jvp": "d29a26fc2f5b91ab5c2548ad5cad154d4e22f677501a6a41c2b6f1b312ac4e7c",
    "k_le/vjp": "1b831c531ee48a343e80604fb79154959c46e4fb804d760c6f3fe0d462c1ac05",
    "k_gt/jvp": "76fa2695d7a1c76e50187fd6bd2bc49f6763f7e859bdd943b94289f3049cf8d3",
    "k_gt/vjp": "2b98b7b9d2a08656f25e9873fd2cb53753a38e06443bd1bdd6ebe11439b43ced",
    "k_ge/jvp": "76fa2695d7a1c76e50187fd6bd2bc49f6763f7e859bdd943b94289f3049cf8d3",
    "k_ge/vjp": "2b98b7b9d2a08656f25e9873fd2cb53753a38e06443bd1bdd6ebe11439b43ced",
    "k_and/jvp": "b73b2490ad0a64e3476cca2000109ca3fb46f76d1649673e60d3892a537c2b3b",
    "k_and/vjp": "82b2735e2a76864cc8da0e3c0189d3e9bda4847d518b39d46c008d587d8c5022",
    "k_or/jvp": "f4510795295dd602d8a3d650b3c2d59326a398ad124b813fd2836256dbb078e3",
    "k_or/vjp": "f63dddba8972575330a5516a030a232e75500a1be3422233d20f16c495c3b903",
    "k_nested/jvp": "5574773a9134c63049bd77177a3993d8a77a902a760ca252c726cca41ed10bf6",
    "k_nested/vjp": "4983e2c57dfd37dec4ce24f6fce83ba90614fd27edf7d52b9d86257b6cf71c17",
    # these two hold the operands of the switch's two sides in named locals (`x + A`, `x - B`, then their difference): the same arithmetic
    "k_vec/jvp": "4ed43bb3359fe80b3ee4da87d2d26a8ec5722ada3c682d5f6f456b075b593b29",
    "k_vec/vjp": "9c9200de3ba60e1552ff9d5babe5c078a1db6a804f7baa3d0de60e5e77be1465",
    "k_three/jvp": "8b78cf276bc9c0a3d163bf4d761575c66791a6f87f9b02780c9ae1dd5eeefbfc",
    "k_three/vjp": "ae1a144e3e01fb37cc92bafb6a95bae80efcdfe1261ce53ff376c633d9eff45e",
    "k_param/jvp": "0b7d4c7e188e3a35925cc0f6dddabde109ddb4bc75c97817ba56c6e8bdfd531b",
    "k_param/vjp": "2c82b6a2535c7fd6ea47917060c3565a7eb50baa5b2b6b9f3339147cc90249f7",
    "k_const_cmp/jvp": "b519e555d9a9fb76efc85311e3eeeedc20eddd0c5596b5e503aa1c0e3de3d5f3",
    "k_const_cmp/vjp": "d03223dca58c9e7f987c192bc4c14c4fd8f1908f10295f1cd3775ef4d148188b",
    # these two lost the loop's self-move of an unchanged carry (`const n = v; v = n;`): nothing else differs; the forward one also has no tangent carry for the position `xs`, which no differentiated input reaches
    "k_loop_carried/jvp": "e014453ad3ccc3c3cf57892f026d33ff2f64a01cc338ba0f7b6c497d86b7f18c",
    "k_loop_carried/vjp": "fc557fa67c1642e30be413497e7d291adc96bbcf4cfd3e5f46b496140ebe1af1",
    "k_loop_sum/jvp": "976326fb3caf731570d751f7b03739c5ad7dcaaf2f2e5d8826c89e31c85bf18b",
    "k_loop_sum/vjp": "b3ed2650a05725ba6e7e114649e983243294fd4e528f298a1fa70e4b05d7401d",
    "k_loop_param/jvp": "61ccc1799224f6725fe08d5a0f9f21120431886486fc6e6b16280630afb44311",
    "k_loop_param/vjp": "f98e724fcd2ffb31d80db1e48849747e785f3bbf45e4ecb9d3e7a74ca9cf0d8b",
    "step/jvp": "d40fd5272014c7544ab0445d4848d95dde6732f8b904356e182741e24e5fbaec",
    "step/vjp": "9349fd05ad84cf6e81fec9653fb2abd4582843f4d80318436769516d61b24904",
}


#: A size check of a row of the interchanged loop: its bound counts the loop's tile or chunk, which the writer takes from the
#: vector width of the machine it writes for, so the figure differs between machines while the text around it does not.
_MACHINE_BOUND = re.compile(
    r"(static_assert\(sizeof\([^;]*\bhawk_(?:tile|w)\b[^;]*\) <= )\d+(, \"host scratch: \w+ is larger than the writer modelled\"\);)"
)


def _machine_free(text: str) -> str:
    """``text`` with each bound the writer models from the machine's vector width written as ``N``."""
    return _MACHINE_BOUND.sub(r"\1N\2", text)


def test_a_machine_bound_is_the_only_figure_written_as_n():
    """The rows of a tile keep their names and types; only the figure of their size check becomes ``N``."""
    line = '    static_assert(sizeof(Real[1 * hawk_tile]) <= 128, "host scratch: hawk_r_t13 is larger than the writer modelled");'
    fixed = '    static_assert(sizeof(Real[4096]) <= 32768, "host scratch: hawk_work_3 is larger than the writer modelled");'
    assert _machine_free(line) == line.replace("<= 128", "<= N")
    assert _machine_free(fixed) == fixed


def test_a_switch_that_only_reaches_the_outputs_affinely_keeps_its_source(tmp_path, cache_dir):
    import hashlib

    import test_diff_jump as t

    @kernel(jump=0.05)
    def step(x: Scalar, t: Param, y: Mutable[Scalar]):
        if x < t:
            y = 1.0
        else:
            y = 0.0

    got = {}
    for k in [getattr(t, n) for n in sorted({n.split("/")[0] for n in PINNED}) if n != "step"] + [step]:
        wrt = ("t",) if "t" in k.arrays else None
        for tag, derive in (("jvp", jvp), ("vjp", vjp)):
            # the unit text as a consumer compiles it alone: with its self-check block (a build's unit text has none: the set carries it)
            text = emit_source(Kernel("g", derive(k, wrt=wrt)), targets=("host",)).sources["host"].text
            got[f"{k.name}/{tag}"] = hashlib.sha256(_machine_free(text).encode()).hexdigest()
    assert got == PINNED


def test_a_switch_that_only_reaches_the_outputs_affinely_keeps_its_rule():
    import test_diff_jump as t

    for k in (t.k_lt, t.k_le, t.k_gt, t.k_ge, t.k_and, t.k_or, t.k_nested, t.k_vec,
              t.k_three, t.k_param, t.k_loop_carried, t.k_loop_sum, t.k_loop_param):
        for derive in (jvp, vjp):
            wrt = ("t",) if "t" in k.arrays else None
            side = derive(k, wrt=wrt).jump
            assert side["rule"] != "altpath_v1" and "engaged" not in side, k.name
    assert jvp(t.k_spline, wrt=("g",)).jump["rule"] == "altpath_v1"


@kernel(jump=H)
def keyed(x: Scalar, t: Param, acc: Mutable[Scalar]):
    y = 0.0
    if x < t:
        y = 1.0
    hawk.scatter(acc)[m.index(m.floor(t * 4.0), 4)] += y


@kernel(jump=H)
def nested(u: Vector[6], s: Param, tally: Mutable[Scalar]):
    c = 0.0
    for i in range(3):
        for j in range(2):
            y = 0.0
            if u[i] < s:
                y = 1.0
            c = c + m.exp(y)
    tally = c


@kernel(jump=H)
def middle(u: Vector[6], s: Param, tally: Mutable[Scalar]):
    c = 0.0
    y = 0.0
    for i in range(6):
        c = c + 1.0
        if c > 3.0:
            break
        if u[i] < s:
            y = y + 1.0
    tally = m.exp(y)


@kernel(jump=H)
def readback(x: Scalar, t: Param, y: Mutable[Scalar]):
    a = 0.0
    if x < t:
        a = 1.0
    y = m.exp(a) * hawk.sum(a)


@kernel(jump=H)
def count_below(x: Vector[3], t: Param, tally: Mutable[Scalar]):
    y = m.where(x < t, 1.0, 0.0)
    tally = m.dot(y, y)


@pytest.mark.parametrize("derive", (jvp, vjp))
@pytest.mark.parametrize("primal, wrt, text", (
    (keyed, ("t",), "picks a row or a bin"),
    (nested, ("s",), "nested `for`"),
    (middle, ("s",), "middle of a loop body"),
    (readback, ("t",), "read across samples")))
def test_what_the_alternate_path_cannot_follow_is_refused_by_name(derive, primal, wrt, text):
    with pytest.raises(hawk.HawkError, match=text):
        derive(primal, wrt=wrt)


def test_a_vector_comparison_is_followed_per_component(tmp_path, cache_dir):
    n = SAMPLES
    hawk.build([count_below, Kernel("g", jvp(count_below, wrt=("t",)))], tmp_path,
               targets=("host",), cache_dir=cache_dir)
    x = np.ascontiguousarray(np.random.default_rng(2).uniform(0.0, 1.0, (3, n)))
    out = np.zeros(n)
    hawk.run(hawk.load(tmp_path, "g"), x=x, t=0.4, dot_t=1.0, dot_tally=out, n_samples=n)
    _within(out, 3.0)
