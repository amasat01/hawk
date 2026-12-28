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


#: sha256 of the emitted source of each derivative below, equal to the v0.7.0 tree's, apart from the host loop helpers' text in the k_loop rows
#: (the kernels whose switched value reaches the outputs only affinely keep the plain rule)
# Re-pinned: a host unit carries the host arms only, so every host source moved.
PINNED = {
    "k_lt/jvp": "9fd4b54c9f491ae1cf8637c99f9a96074452099a07eed19bfba80aeeba40ce62",
    "k_lt/vjp": "5ad439df1e05e9fe03d0bfe3494d963afec5afd1a702fbdfbe1420399945c729",
    "k_le/jvp": "9fd4b54c9f491ae1cf8637c99f9a96074452099a07eed19bfba80aeeba40ce62",
    "k_le/vjp": "5ad439df1e05e9fe03d0bfe3494d963afec5afd1a702fbdfbe1420399945c729",
    "k_gt/jvp": "93d4b2476a96a9b2808aebc7a6f181dbad18fdc9d354ff4ed145e041003767db",
    "k_gt/vjp": "c7b7ef20484564ff608bd6368c20e0b0429426d17b21862c7077e5708b437689",
    "k_ge/jvp": "93d4b2476a96a9b2808aebc7a6f181dbad18fdc9d354ff4ed145e041003767db",
    "k_ge/vjp": "c7b7ef20484564ff608bd6368c20e0b0429426d17b21862c7077e5708b437689",
    "k_and/jvp": "774adf53bbbff04a5f27e957e8db4808718e99ec239a972dd00b18ccca18056c",
    "k_and/vjp": "5c723d67ecebf2fe68922a10ab473e0e605fb1ffe0998e40c2ef206b3004a4d2",
    "k_or/jvp": "de1b0876084978ea4ba5f9320999451a9acf9053828afc04628562f84c00b00f",
    "k_or/vjp": "4ac8d21a3e619cb0771251282bac21c217639ad6f54d29075f42706e59cff9dd",
    "k_nested/jvp": "4584d0aceb64aed2376e86ada6936204c4851f7d53d74bb8a4fcc26f5045ad3f",
    "k_nested/vjp": "7fe07b19bc09a4f0e2df09512456b324e135342e57a09937704cb59cf990af44",
    # these two hold the operands of the switch's two sides in named locals (`x + A`, `x - B`, then their difference): the same arithmetic
    "k_vec/jvp": "10c54c7beeb38769d3dcda3522717dcae8487c7eb4638eecbbcfc2dad7012c67",
    "k_vec/vjp": "08d2f9182382d3eb894cead7cc25a7950a6faad545b0b8c8092c93ab9f2a7aed",
    "k_three/jvp": "c969657fc417e70493422df0724a9584dac9aa49e413c545f29d63fa184ee392",
    "k_three/vjp": "5c3f80fadef074b6f9ab707175cb4cc94bab9b38d89dcb29475e3ef8e775ac40",
    "k_param/jvp": "2cbc462a9a58ea862eef27a860ff2d8207c73ca66158b7904c7e879bbae1a8e8",
    "k_param/vjp": "fa3f0195fcaf3860588990d8fbde7e7da40d65ea40f5a4201b03ccc4137c8e80",
    "k_const_cmp/jvp": "657e8308a193f0622af269058228b00a229de145f1a396fd89f1c457f4d095fc",
    "k_const_cmp/vjp": "d5acaff079cff22ce2852235a9fdb1c0b617196c1c529ba192230b93267aba7a",
    # these two lost the loop's self-move of an unchanged carry (`const n = v; v = n;`): nothing else differs; the forward one also has no tangent carry for the position `xs`, which no differentiated input reaches
    "k_loop_carried/jvp": "da81eabeff22d3b683eb41856a69702406d7e113f887adc136192fc2ba5b8c2f",
    "k_loop_carried/vjp": "0083dd9913886890ab3fe55028e753faa421f79db5c8650aed87410ccdcd86ac",
    "k_loop_sum/jvp": "7dfeadb7f311942d3ab9ead54fe7c8c63cec5720272147a8ab71e34fcec3a61d",
    "k_loop_sum/vjp": "48cace3443d768f5528c95d89cee3a1148d375d4e6c523d177f9f45e7269763c",
    "k_loop_param/jvp": "445873f9f472b9abd28ca6adf2cf01d8b044bbbc7958a639e8afe460406984a7",
    "k_loop_param/vjp": "67c0f2be0dd391e9bc6ee02b82fa9284eea91864224667e7d254a2a1f9e28b57",
    "step/jvp": "0e10f075736e47cadb7c9c4b9675bd8ea1d49039a16a458426bce12ba44b7da3",
    "step/vjp": "97bd726030d912d332d7b92ac986710c4ec565e2757387ffbbcfb6c42d653c2d",
}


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
            got[f"{k.name}/{tag}"] = hashlib.sha256(text.encode()).hexdigest()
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
