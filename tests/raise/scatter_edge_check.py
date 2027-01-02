"""The scatter kernels of the automatic contract, of the edge rules and of the ordered minimum and maximum,
raised by the driver, against hawk. Hawk states a keyed add as compensated, ordered or plain, so each twin is a hawk
scatter whose Update is restated with the summation and the edge rule the C++ spells, through the
IR call hawk's own derivatives use. The built units are checked on random keys, some outside the
plane, against `np.add.at` on the key the rule maps to (the oracle); a bin may differ by one
rounding per add that meets there, so the bound is the number of samples times epsilon times the
sum of magnitudes. A fold is exact (a minimum or a maximum is one of the values), so a built unit must equal
`np.minimum.at` or `np.maximum.at` from the plane's starting value."""
import os
import pathlib

import numpy as np

import hawk
from hawk import _ir
from hawk.trace.kernel import Kernel

import ops_common as common

out = pathlib.Path(os.environ["AETHER_RAISE_TESTS"]) / "out" / "scatter_edge_driver"
RNG = np.random.default_rng(20261208)
SIZE = 256
LENGTH = 16


@hawk.kernel
def plain(key: hawk.Index, value: hawk.Scalar, bins: hawk.WideOut[hawk.Scalar]):
    hawk.scatter(bins, contract="plain", edge="unchecked")[key] += value


@hawk.kernel
def compensated(key: hawk.Index, value: hawk.Scalar, bins: hawk.WideOut[hawk.Scalar]):
    hawk.scatter(bins, edge="unchecked")[key] += value


@hawk.kernel
def orderedMin(key: hawk.Index, value: hawk.Scalar, bins: hawk.WideOut[hawk.Scalar]):
    hawk.scatter(bins, contract="ordered", edge="unchecked")[key].min(value)


@hawk.kernel
def orderedMax(key: hawk.Index, value: hawk.Scalar, bins: hawk.WideOut[hawk.Scalar]):
    hawk.scatter(bins, contract="ordered", edge="unchecked")[key].max(value)


def twin(base: Kernel, summation: str, edge: str) -> Kernel:
    """`base` with the Update of `bins` restated: the summation, no stated order, and the edge rule.
    The companion plane of a compensated add keeps the update it has."""
    restated = []
    for sink in base.sinks:
        if sink.field_text("name") != "bins":
            restated.append(sink)
            continue
        restated.append(_ir.make_node(
            "Update", _ir.type_of(sink), list(sink.operands), name="bins", op="add",
            summation=summation, order="any", conflict="unique", returns_old=False, reduced=None,
            edge=edge, axes=()))
    return Kernel("twin", tuple(restated), base.arrays)


TWINS = {"scatterAuto": twin(plain, "auto", "unchecked"), "scatterClamp": twin(plain, "auto", "clamp"),
         "scatterWrap": twin(plain, "auto", "wrap"), "scatterZero": twin(plain, "auto", "zero"),
         "scatterEdgeDefault": twin(compensated, "compensated", "clamp")}
#: The bin each rule maps a key to; None drops the add.
MAPS = {"scatterClamp": lambda k: np.clip(k, 0, LENGTH - 1), "scatterEdgeDefault": lambda k: np.clip(k, 0, LENGTH - 1),
        "scatterWrap": lambda k: k % LENGTH, "scatterZero": lambda k: np.where((k >= 0) & (k < LENGTH), k, -1)}


FOLDS = {"orderedMin": (orderedMin, np.minimum, np.inf), "orderedMax": (orderedMax, np.maximum, -np.inf)}


def fold_checks() -> list[str]:
    """The built ordered folds on random keys inside the plane, against `np.minimum.at` and `np.maximum.at`."""
    lines = []
    value = RNG.normal(size=SIZE)
    key = RNG.integers(0, LENGTH, SIZE, dtype=np.int32)
    for name, (_, ufunc, start) in FOLDS.items():
        bins = np.full(LENGTH, start)
        hawk.deploy(common.raised(out, name), targets=("host",))(key=key, value=value, bins=bins)
        want = np.full(LENGTH, start)
        ufunc.at(want, key, value)
        lines.append(f"{name}: {'equal to' if np.array_equal(bins, want) else 'DIFFERENT from'} the reference")
    return lines


def values_checks() -> list[str]:
    """The built units on random keys, against `np.add.at`."""
    lines = []
    value = RNG.normal(size=SIZE)
    for name in TWINS:
        inside = name == "scatterAuto"
        key = RNG.integers(0, LENGTH, SIZE, dtype=np.int32) if inside else RNG.integers(-LENGTH, 2 * LENGTH, SIZE, dtype=np.int32)
        bins = np.zeros(LENGTH)
        hawk.deploy(common.raised(out, name), targets=("host",))(key=key, value=value, bins=bins)
        where = key if inside else MAPS[name](key)
        want = np.zeros(LENGTH)
        np.add.at(want, where[where >= 0], value[where >= 0])
        limit = SIZE * common.EPS * np.abs(value).sum()
        worst = float(np.max(np.abs(bins - want)))
        state = "within the bound" if worst <= limit else "OUTSIDE the bound"
        lines.append(f"{name}: worst difference {worst:.3g}, bound {limit:.3g}: {state}")
    return lines


if __name__ == "__main__":
    for name, kernel in TWINS.items():
        print(common.digest_line(out, name, kernel))
    for name, (kernel, _, _) in FOLDS.items():
        print(common.digest_line(out, name, kernel))
    print("\n".join(values_checks() + fold_checks()))
