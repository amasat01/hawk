"""Checks of the launch recipes: kernels called through jax's foreign-function interface.

Run from test_binding.py on a host context, only where jax is installed. The kernels are the door's
own fixture units; the oracles are the NumPy formula of each kernel and math.fsum for the sum.
"""

import math
import os
import struct
import sys
import threading

import jax
import jax.numpy as jnp
import numpy as np

import _aerie as o

jax.config.update("jax_enable_x64", True)

EXT = "dylib" if sys.platform == "darwin" else "so"
FIXTURE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "build", f"libfixture_unit.{EXT}"
)
TARGET = "aerie_launch_recipe"
EPS = np.finfo(np.float64).eps
N = 1000


def digest(byte):
    """The 32-byte digest of a fixture unit: its one byte repeated."""
    return bytes([byte]) * o.EG_DIGEST_BYTES


def uniform(value):
    """A float64 uniform as the bytes of its slot's dtype."""
    return struct.pack("<d", value)


def call(number, shapes, *operands, **options):
    """The results of the recipe `number` called through jax's foreign-function interface."""
    types = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in shapes]
    function = jax.ffi.ffi_call(TARGET, types, **options)
    return function(*operands, recipe=np.int64(number))


class Kernel:
    """A fixture unit with its plan on a door, and the slot numbers of its names."""

    def __init__(self, door, name, byte, n_samples, structure=o.EG_STRUCTURE_HOST_TEAM):
        """Load the unit and make a plan over `n_samples` samples."""
        self.door = door
        self.unit = door.unit_load(FIXTURE, name, digest(byte))
        self.slot = {n: i for i, n in enumerate(door.unit_slot_names(self.unit))}
        self.plan = door.plan_new(self.unit, structure, o.EG_REDUCE_COMPENSATED, n_samples)
        self.held = []  # the arrays of planes bound beforehand: alive as long as the plan is

    def bind_beforehand(self, name, array):
        """Bind a plane the calls do not carry; it stays bound between calls."""
        plane = self.door.plane_wrap(array)
        self.door.bind(self.plan, [self.slot[name]], [plane])
        self.held.append((array, plane))

    def close(self):
        """Free the plan, the planes bound beforehand and the unit."""
        self.door.plan_free(self.plan)
        for _, plane in self.held:
            self.door.plane_free(plane)
        self.door.unit_free(self.unit)


def check_formula(door, done):
    """Rows (a) and (b): a kernel called eagerly, under jit and under vmap equals its formula."""
    kernel = Kernel(door, "axpb", 0xA1, N)
    a, b = 2.5, -1.25
    door.bind(kernel.plan, [], [], [kernel.slot["a"], kernel.slot["b"]], [uniform(a), uniform(b)])
    number = door.launch_recipe(kernel.plan, [kernel.slot["x"]], [kernel.slot["y"]])
    x = np.random.default_rng(3).standard_normal(N)
    want = a * x + b
    # one multiply and one add, fused or not: each rounds at most eps / 2 of its own magnitude
    bound = EPS * (np.abs(a * x) + abs(b))
    (got,) = call(number, [((N,), np.float64)], jnp.asarray(x))
    assert (np.abs(np.asarray(got) - want) <= bound).all()
    done.append("launch_recipe: a kernel called through ffi_call equals a * x + b within eps")
    jitted = jax.jit(lambda v: call(number, [((N,), np.float64)], v)[0] + 0.0)
    assert (np.abs(np.asarray(jitted(jnp.asarray(x))) - want) <= bound).all()
    rows = np.random.default_rng(4).standard_normal((3, N))
    batched = jax.vmap(lambda v: call(number, [((N,), np.float64)], v, vmap_method="sequential")[0])
    assert (
        np.abs(np.asarray(batched(jnp.asarray(rows))) - (a * rows + b))
        <= EPS * (np.abs(a * rows) + abs(b))
    ).all()
    done.append("launch_recipe: the same kernel under jax.jit and jax.vmap (sequential) equals it")
    door.launch_recipe_free(number)
    kernel.close()


def check_sum(door, done):
    """Row (c): a kernel that sums over samples returns the finished cell."""
    kernel = Kernel(door, "prefixsum", 0xBC, N)
    count = np.zeros(1, dtype=np.uint32)
    kernel.bind_beforehand("index_count", count)
    door.set_count(kernel.plan, N)
    number = door.launch_recipe(kernel.plan, [kernel.slot["x"]], [kernel.slot["tot"]])
    x = np.random.default_rng(5).standard_normal(N) * 1e3
    (total,) = call(number, [((1,), np.float64)], jnp.asarray(x))
    # The fixture kernel adds each row of four samples in plain arithmetic, at most 3 additions of
    # unit roundoff eps / 2 on the magnitudes of the row; the door then sums the rows compensated,
    # which adds 2 eps |s| + n eps^2 sum |x| (Higham, Accuracy and Stability, ch. 4).
    exact = math.fsum(x)
    bound = 1.5 * EPS * np.abs(x).sum() + 2 * EPS * abs(exact) + N * EPS**2 * np.abs(x).sum()
    assert abs(float(total[0]) - exact) <= bound, (float(total[0]), exact, bound)
    # the same plan launched directly gives the very bits the call gave
    direct_total = np.zeros(1)
    planes = [door.plane_wrap(array) for array in (direct_total, x, count)]
    direct = door.plan_new(kernel.unit, o.EG_STRUCTURE_HOST_TEAM, o.EG_REDUCE_COMPENSATED, N)
    slot = kernel.slot
    door.bind(direct, [slot["tot"], slot["x"], slot["index_count"]], planes)
    door.set_count(direct, N)
    door.launch(direct)
    assert float(total[0]) == float(direct_total[0])
    door.plan_free(direct)
    for plane in planes:
        door.plane_free(plane)
    done.append("launch_recipe: a sum over samples returns the finished cell, equal to math.fsum")
    door.launch_recipe_free(number)
    kernel.close()


def scatter(idx, jdx, val, table, size):
    """The formula of the fixture's scatter: acc[idx[i]] += val[i] * table[jdx[i]]."""
    acc = np.zeros(size)
    np.add.at(acc, idx, val * table[jdx])
    return acc


def check_state(door, done, raises):
    """Rows (d) and the clear: a carried state, a different result buffer, a flagged result."""
    rng = np.random.default_rng(6)
    size = 16
    # the fixture's scatter adds into its target without atomics: it runs one partition at a time
    kernel = Kernel(door, "scatp", 0x72, N, o.EG_STRUCTURE_HOST_SERIAL)
    table = rng.standard_normal(8)
    kernel.bind_beforehand("tbl", table)
    idx = rng.integers(0, size, N).astype(np.int32)
    jdx = rng.integers(0, 8, N).astype(np.int32)
    val = rng.standard_normal(N)
    state = rng.standard_normal(size)
    slot = kernel.slot
    inputs = [slot["idx"], slot["jdx"], slot["val"], None]
    shape = [((size,), np.float64)]
    operands = (jnp.asarray(idx), jnp.asarray(jdx), jnp.asarray(val), jnp.asarray(state))
    # one accumulation of a sum of up to N products: each rounds at most eps / 2 of the running
    # magnitude, which the sum of the magnitudes bounds
    magnitude = scatter(idx, jdx, np.abs(val), np.abs(table), size)
    bound = N * EPS * (magnitude + np.abs(state))
    want = state + scatter(idx, jdx, val, table, size)
    carried = door.launch_recipe(kernel.plan, inputs, [slot["acc"]], aliases=[(3, 0)])
    # the framework is not told of the alias: it hands the call a result buffer of its own, and
    # the carried state must still be what the kernel accumulates into
    (got,) = call(carried, shape, *operands)
    assert (np.abs(np.asarray(got) - want) <= bound).all()
    assert np.array_equal(np.asarray(operands[3]), state), "the operand is not changed"
    # told of it, the framework hands back the operand's own buffer: nothing moves
    (got,) = call(carried, shape, *operands, input_output_aliases={3: 0})
    assert (np.abs(np.asarray(got) - want) <= bound).all()
    done.append("launch_recipe: an aliased carried state survives a different result buffer")
    # a result no one clears starts from what its buffer held, and a flagged one from zero
    kept = door.launch_recipe(kernel.plan, inputs, [slot["acc"]])
    cleared = door.launch_recipe(kernel.plan, inputs, [slot["acc"]], zero=[0])
    (got,) = call(kept, shape, *operands, input_output_aliases={3: 0})
    assert (np.abs(np.asarray(got) - want) <= bound).all()
    (got,) = call(cleared, shape, *operands, input_output_aliases={3: 0})
    assert (np.abs(np.asarray(got) - scatter(idx, jdx, val, table, size)) <= bound).all()
    done.append("launch_recipe: a result flagged in zero is cleared before the launch")
    e = raises(
        ValueError,
        lambda: door.launch_recipe(kernel.plan, inputs, [slot["acc"]], zero=[0], aliases=[(3, 0)]),
        "launch_recipe: a cleared result that carries an alias",
    )
    assert "is not cleared" in str(e)
    for number in (carried, kept, cleared):
        door.launch_recipe_free(number)
    kernel.close()


def check_refusals(door, done, raises):
    """Rows (e) and (g): the refusals, each by name, and a freed recipe."""
    kernel = Kernel(door, "axpb", 0xA1, N)
    door.bind(kernel.plan, [], [], [2, 3], [uniform(1.0), uniform(0.0)])
    slot = kernel.slot
    number = door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]])
    shape = [((N,), np.float64)]
    # the door's own sentence for a float32 plane in a float64 slot
    plane = door.plane_wrap(np.zeros(N, dtype=np.float32))
    refused = raises(
        o.BadRequest,
        lambda: door.bind(kernel.plan, [slot["x"]], [plane]),
        "bind: a float32 plane in a float64 slot",
    )
    door.plane_free(plane)
    sentence = str(refused)
    wrong = jnp.zeros(N, dtype=jnp.float32)
    e = raises(
        jax.errors.JaxRuntimeError,
        lambda: np.asarray(call(number, shape, wrong)[0]),
        "launch_recipe: a float32 operand in a float64 slot",
    )
    assert sentence in str(e), (sentence, str(e))
    done.append("launch_recipe: a wrong element type is refused with the door's own sentence")
    unknown = 1 << 40
    e = raises(
        jax.errors.JaxRuntimeError,
        lambda: np.asarray(call(unknown, shape, jnp.zeros(N))[0]),
        "launch_recipe: an unknown recipe number",
    )
    assert f"launch recipe {unknown} is not registered" in str(e), str(e)
    e = raises(
        jax.errors.JaxRuntimeError,
        lambda: np.asarray(call(number, shape, jnp.zeros(N), jnp.zeros(N))[0]),
        "launch_recipe: two operands for a recipe of one",
    )
    assert "takes 1 operands and 1 results, this call has 2 and 1" in str(e), str(e)
    done.append("launch_recipe: an unknown number and a wrong count of buffers are refused by name")
    e = raises(
        ValueError,
        lambda: door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]], aliases=[(0, 0)]),
        "launch_recipe: an alias of an operand that takes a slot",
    )
    assert "takes no slot" in str(e)
    e = raises(ValueError, lambda: door.plan_free(kernel.plan), "plan_free: a plan a recipe runs")
    assert "free the recipe first" in str(e)
    e = raises(ValueError, lambda: door.ctx_free(), "ctx_free: a context that serves a recipe")
    assert "free them first" in str(e)
    door.launch_recipe_free(number)
    e = raises(
        jax.errors.JaxRuntimeError,
        lambda: np.asarray(call(number, shape, jnp.zeros(N))[0]),
        "launch_recipe: a freed recipe",
    )
    assert f"launch recipe {number} is not registered" in str(e), str(e)
    e = raises(ValueError, lambda: door.launch_recipe_free(number), "launch_recipe_free: twice")
    assert "is not registered" in str(e)
    done.append("launch_recipe_free: a freed recipe is refused when called and when freed again")
    kernel.close()


def check_key(door, done, raises):
    """Row (h): a recipe registered under the caller's key is called by that key and no other."""
    kernel = Kernel(door, "axpb", 0xA1, N)
    door.bind(
        kernel.plan, [], [], [kernel.slot["a"], kernel.slot["b"]], [uniform(2.0), uniform(1.0)]
    )
    slot = kernel.slot
    key = (1 << 62) + 5
    assert door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]], key=key) == key
    x = np.random.default_rng(6).standard_normal(N)
    (got,) = call(key, [((N,), np.float64)], jnp.asarray(x))
    assert (np.abs(np.asarray(got) - (2.0 * x + 1.0)) <= EPS * (np.abs(2.0 * x) + 1.0)).all()
    e = raises(
        ValueError,
        lambda: door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]], key=key),
        "launch_recipe: a key in use",
    )
    assert f"launch recipe key {key} is registered already" in str(e), str(e)
    raises(
        ValueError,
        lambda: door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]], key=-1),
        "launch_recipe: a negative key",
    )
    # a number made without a key never lands on a key in use
    made = door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]])
    assert made != key
    door.launch_recipe_free(made)
    door.launch_recipe_free(key)
    assert door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]], key=key) == key
    door.launch_recipe_free(key)
    done.append(
        "launch_recipe: a key names its recipe, a key in use is refused, a freed key is free"
    )
    kernel.close()


def check_threads(door, done):
    """Row (f): two threads calling one recipe get what each asked for."""
    kernel = Kernel(door, "axpb", 0xA1, N)
    a, b = 3.0, 0.5
    door.bind(kernel.plan, [], [], [kernel.slot["a"], kernel.slot["b"]], [uniform(a), uniform(b)])
    number = door.launch_recipe(kernel.plan, [kernel.slot["x"]], [kernel.slot["y"]])
    shape = [((N,), np.float64)]
    failures = []

    def worker(seed):
        rng = np.random.default_rng(seed)
        for _ in range(200):
            x = rng.standard_normal(N)
            got = np.asarray(call(number, shape, jnp.asarray(x))[0])
            if (np.abs(got - (a * x + b)) > EPS * (np.abs(a * x) + abs(b))).any():
                failures.append(seed)
                return

    threads = [threading.Thread(target=worker, args=(seed,)) for seed in (10, 11)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures, failures
    done.append("launch_recipe: two threads calling one recipe 200 times each get their own values")
    door.launch_recipe_free(number)
    kernel.close()


def run(done, raises, backends):
    """Run every row on a host context of the cpu library; `raises` is the harness's check."""
    door = o.Door(backends["cpu"])
    platform = o.launch_platform(door.ctx_info()["device_type"])
    jax.ffi.register_ffi_target(TARGET, o.launch_target(), platform=platform)
    refused = raises(ValueError, lambda: o.launch_platform(99), "launch_platform: an unserved type")
    assert "DLPack device type 99" in str(refused)
    done.append(
        "launch_platform: the framework's platform name of a door's memory; another type is refused"
    )
    check_formula(door, done)
    check_sum(door, done)
    check_state(door, done, raises)
    check_refusals(door, done, raises)
    check_key(door, done, raises)
    check_threads(door, done)
