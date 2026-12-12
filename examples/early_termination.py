# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Early-termination demo: a batch whose samples stop at different times.

Every trajectory is a planar two-body orbit. Depending on how it is seeded, a trajectory either falls below a collision
radius or crosses an escape radius at some point along the way, and once it does it stops changing. The step kernel
keeps a count of the samples still going; a guard on that count skips the whole step once every sample has terminated,
so the remaining replays of the horizon do no work. hawk traces the ONE kernel that does all of this (RK4 step,
termination test, live-count update) and runs it on the host, with the guard read before every two-step replay.

Run it with ``python examples/early_termination.py`` (needs no GPU). A device run of the guarded graph against the
unguarded one is not part of this script.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import tempfile
import time

import numpy as np

import hawk


#: Gravitational parameter of the central body, in the demo's own units.
MU = 1.0
#: A sample terminates once its squared radius leaves ``(r_col**2, r_esc**2)``.
R_ESC = 1.5
R_COL = 0.2
#: Bins the printed lifetime histogram spans the REALISED lifetime range
#: with (not the full horizon -- see ``report``'s label).
HIST_BINS = 10


# --------------------------------------------------------------------------- #
# Seeding: every orbit is drawn from a band that is guaranteed to terminate.
# --------------------------------------------------------------------------- #
def seed_states(batch: int, seed: int) -> np.ndarray:
    """A ``(4, batch)`` float64 plane of planar orbit seeds, ``(rx, ry, vx, vy)``.

    Each seed starts at radius 1 with purely tangential speed ``u``, drawn
    from one of two bands: ``u`` in ``(0.1, 0.5)`` is a sub-circular ellipse
    whose periapsis falls below ``R_COL``; ``u`` in ``(1.12, 1.6)`` is
    super-circular and either escapes outright or reaches an apoapsis beyond
    ``R_ESC``. Gravity-only orbits with ``u`` in the untouched middle band
    (roughly ``0.5`` to ``1.1``) never cross either radius, so that band is
    never sampled here -- every seed this function returns is one this
    demo's horizon is long enough to terminate.
    """
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0.0, 2.0 * np.pi, batch)
    collide = rng.uniform(0.1, 0.5, batch)
    escape = rng.uniform(1.12, 1.6, batch)
    speed = np.where(rng.uniform(size=batch) < 0.5, collide, escape)
    return np.stack([
        np.cos(angle),
        np.sin(angle),
        -speed * np.sin(angle),
        speed * np.cos(angle),
    ])


# --------------------------------------------------------------------------- #
# The kernel: ONE traced hawk kernel = one RK4 step, gated by a live count.
# --------------------------------------------------------------------------- #
def step_kernel():
    """Trace the gated RK4 step.

    ``alive``/``alive_next`` are explicit 0/1 planes (``T.Terminated`` is
    read-only, so a terminated sample's own flag has to be carried this way).
    ``age``/``age_next`` ping-pong an increment-while-alive counter
    (``age_next = age + alive``): once a sample's ``alive`` reaches 0, its age
    stops advancing, so the age plane read back at the end IS that sample's
    termination step -- there is no per-replay step-number parameter to read
    it from, because a captured graph replay cannot see a scalar that varies
    per replay (a ``Param`` freezes at capture time).

    ``n_active`` is a one-cell accumulator, seeded to the batch size by the
    caller and never re-zeroed: every launch subtracts exactly the number of
    samples that terminate on THIS step (``still - alive``, zero for a sample
    that stays alive or was already dead), so it decays monotonically to zero
    as the batch finishes. A by-key plane must be a float type (there is
    no integer atomic accumulate), so the caller views this float32 cell as
    uint32 to build the graph's skip guard -- exact for batches under 2**24
    samples, comfortably above anything this demo runs.

    A dead sample's own step is a mathematical no-op (``x_next = x``,
    ``alive_next = 0``, ``age_next = age``, the accumulator's contribution
    ``still - alive = 0 - 0 = 0``) -- this is WHY the unguarded graph arm
    (which never skips, so it re-runs this no-op every remaining step) still
    lands bit-for-bit on the same final state as the guarded one.
    """
    import hawk.math as hm

    def rhs(s):
        r2 = s[0] * s[0] + s[1] * s[1]
        inv_r3 = hm.rsqrt(r2 * r2 * r2)
        return hm.vec(s[2], s[3], -MU * s[0] * inv_r3, -MU * s[1] * inv_r3)

    @hawk.kernel
    def et_step(
        x: hawk.Vector[4],
        alive: hawk.Scalar,
        age: hawk.Scalar,
        dt: hawk.Param,
        r_esc2: hawk.Param,
        r_col2: hawk.Param,
        x_next: hawk.Mutable[hawk.Vector[4]],
        alive_next: hawk.Mutable[hawk.Scalar],
        age_next: hawk.Mutable[hawk.Scalar],
        n_active: hawk.Mutable[hawk.Scalar],
    ):
        k1 = rhs(x)
        k2 = rhs(x + (0.5 * dt) * k1)
        k3 = rhs(x + (0.5 * dt) * k2)
        k4 = rhs(x + dt * k3)
        xn = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        r2 = xn[0] * xn[0] + xn[1] * xn[1]
        zero = alive * 0
        one = zero + 1
        live = alive != 0
        still = hm.select(
            live, hm.select(r2 < r_esc2, hm.select(r2 > r_col2, one, zero), zero), zero
        )

        x_next = hm.select(live, xn, x)
        alive_next = still
        age_next = age + alive
        hawk.scatter(n_active)[0] += still - alive

    return et_step



def build_artifact(directory, targets) -> object:
    """Emit, compile and publish the step kernel into ``directory``."""
    return hawk.build([step_kernel()], pathlib.Path(directory), mode="float32", targets=tuple(targets))


def check_manifest(bundle) -> dict:
    """Read the published manifest back and check its top-level keys come in the contractual order."""
    from hawk.artifact import TOP_LEVEL_KEY_ORDER_V2

    doc = json.loads(pathlib.Path(bundle.manifest_path).read_text())
    assert list(doc) == [key for key in TOP_LEVEL_KEY_ORDER_V2 if key in doc], list(doc)
    return doc



# --------------------------------------------------------------------------- #
# The run: two ping-pong planes, one guard on the live count.
# --------------------------------------------------------------------------- #
def _fresh_planes(state: np.ndarray, batch: int) -> tuple:
    """Ping-pong ``x``/``alive``/``age`` planes plus the live-count cell: every sample starts alive with age 0 and the
    count starts at ``batch`` (the decrement form the kernel implements needs no zeroing between launches)."""
    x = [np.ascontiguousarray(state, dtype=np.float32), np.zeros((4, batch), dtype=np.float32)]
    alive = [np.ones(batch, dtype=np.float32), np.zeros(batch, dtype=np.float32)]
    age = [np.zeros(batch, dtype=np.float32), np.zeros(batch, dtype=np.float32)]
    count = np.full(1, batch, dtype=np.float32)
    return x, alive, age, count


def _bind_pair(plan, planes, dt, r_esc2, r_col2) -> list:
    """Both ping-pong directions of one plan, sharing the same count cell."""
    x, alive, age, count = planes
    shared = dict(dt=dt, r_esc2=r_esc2, r_col2=r_col2, n_active=count)
    return [
        plan.bind(x=x[0], alive=alive[0], age=age[0], x_next=x[1], alive_next=alive[1], age_next=age[1], **shared),
        plan.bind(x=x[1], alive=alive[1], age=age[1], x_next=x[0], alive_next=alive[0], age_next=age[0], **shared),
    ]


class CountingGuard(hawk.SkipGuard):
    """A nonzero guard on the live count that counts how often it is read on the host."""

    def __init__(self, count) -> None:
        """Guard on ``count`` (the float cell viewed as ``uint32``, exact below 2**24 samples)."""
        super().__init__(count.view(np.uint32))
        self.reads = 0

    def evaluate(self) -> bool:
        """Read the guard, and count the read."""
        self.reads += 1
        return super().evaluate()


def run_host(state: np.ndarray, dt: float, r_esc: float, r_col: float, steps: int) -> dict:
    """Run the horizon on the host, evaluating the guard before every two-step replay, and check that a replay after
    every sample has terminated changes nothing while a restored count lets the step run again."""
    if steps % 2:
        raise ValueError(f"a pair-launch replay advances two steps, so steps must be even; got {steps}")
    batch = state.shape[1]
    replays = steps // 2
    plan = hawk.deploy(step_kernel(), scalar_type="float32", targets=("host",))
    planes = _fresh_planes(state, batch)
    x, alive, age, count = planes
    pair = _bind_pair(plan, planes, dt, float(r_esc) ** 2, float(r_col) ** 2)
    guard = CountingGuard(count)

    def replay() -> None:
        if guard.evaluate():
            pair[0].launch()
            pair[1].launch()

    start = time.perf_counter()
    for _ in range(replays):
        replay()
    wall_per_step = (time.perf_counter() - start) / steps

    active_after = int(count[0])
    last_termination = int(age[0].max())
    hist, _ = np.histogram(age[0], bins=HIST_BINS, range=(0, max(last_termination, 1)))

    alive[0][:] = 1.0                       # force alive back on: the count is already 0, so nothing may change
    before = x[0].tobytes()
    for _ in range(replays):
        replay()
    after = x[0].tobytes()
    count_stays_zero = int(count[0]) == 0

    count[0] = float(batch)                 # positive control: a nonzero count must let the step run again
    replay()
    return {
        "host_syncs": guard.reads,
        "wall_per_step": wall_per_step,
        "active_after": active_after,
        "last_termination": last_termination,
        "lifetime_histogram": hist.tolist(),
        "skip_frozen": before == after,
        "skip_count_zero": count_stays_zero,
        "skip_control_runs": x[0].tobytes() != after,
    }


def run_demo(steps: int | None = None, batch: int | None = None, dt: float = 0.01, seed: int = 0,
             r_esc: float = R_ESC, r_col: float = R_COL, target: str = "host", verbose: bool = True) -> dict:
    """Build, run and check on the host; returns every measured number. ``target`` is ``"host"``, the one target
    this script runs."""
    if target != "host":
        raise ValueError(f"target {target!r}: this script runs the host target only")
    batch = 1024 if batch is None else batch
    steps = 400 if steps is None else steps
    state = seed_states(batch, seed)
    with tempfile.TemporaryDirectory() as tmpdir:
        bundle = build_artifact(pathlib.Path(tmpdir) / "early_termination", ("host",))
        manifest = check_manifest(bundle)
    results = {"target": target, "steps": steps, "batch": batch, "dt": dt, "r_esc": r_esc, "r_col": r_col,
               "exec_targets": manifest["exec_targets"], **run_host(state, dt, r_esc, r_col, steps)}
    if verbose:
        report(results)
    assert results["active_after"] == 0, (
        f"not every sample terminated within {steps} steps ({results['active_after']} still active); raise steps")
    assert results["skip_frozen"], "a replay after all-terminated changed the state: the guard did not skip the step"
    assert results["skip_count_zero"], "the live count moved after all-terminated"
    assert results["skip_control_runs"], "restoring a nonzero live count did not let the step run"
    return results


def report(results: dict) -> None:
    """Print the acceptance numbers and the timing line."""
    print(f"target            : {results['target']} (manifest exec_targets {results['exec_targets']})")
    print(f"batch x steps     : {results['batch']} x {results['steps']} at dt = {results['dt']}")
    print(f"escape / collide  : r > {results['r_esc']} / r < {results['r_col']}")
    print(f"samples still active after the horizon : {results['active_after']} (expected 0)")
    print(f"lifetime histogram ({HIST_BINS} bins over the REALISED lifetime range [0, {results['last_termination']}]):",
          results["lifetime_histogram"])
    print(f"replay after all-terminated: state bit-identical = {results['skip_frozen']}, count stays 0 = {results['skip_count_zero']}")
    print(f"positive control (count restored nonzero): step runs = {results['skip_control_runs']}")
    print(f"host syncs        : {results['host_syncs']}")
    print(f"wall per step (demo measurement, not a benchmark): {results['wall_per_step'] * 1e6:.1f} us")


def main(argv=None) -> int:
    """Command line: run the host demo with the horizon and batch given."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=None, help="horizon in steps (even)")
    parser.add_argument("--batch", type=int, default=None, help="samples")
    args = parser.parse_args(argv)
    run_demo(steps=args.steps, batch=args.batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
