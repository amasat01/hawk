"""The kernels written with the small values of a launch, the terminated mask and the sums over all the
samples under a contract, raised by the driver, against hawk. For each kernel: a hawk-authored twin,
the digest of the canonical form of both, and the built unit on random inputs against a NumPy
reference stated here (the oracle)."""
import os
import pathlib

import numpy as np

import hawk
from hawk import Mutable, Terminated, _ir
from hawk.trace import decl
from hawk.trace.kernel import Kernel
from hawk.trace.value import n_samples, sample_index, sample_position
from plane_report import with_corrections

here = pathlib.Path(os.environ["AETHER_RAISE_TESTS"])
SAMPLES = 10
RNG = np.random.default_rng(20261203)
EPS = np.finfo(np.float64).eps


@hawk.kernel
def samplePlace(index: Mutable[hawk.Index], position: Mutable[hawk.Index], count: Mutable[hawk.Index]):
    index = sample_index()
    position = sample_position()
    count = n_samples()


@hawk.kernel(steps=1)  # the one step the raise states: the repeat until done is the runner's, not the author's
def finishAbove(x: hawk.Scalar, y: Mutable[hawk.Scalar], terminated: Terminated):
    y = x * 2.0
    terminated = y > 3.0


@hawk.kernel
def scatterTotals(key: hawk.Index, value: hawk.Scalar, bins: hawk.WideOut[hawk.Scalar],
                  orderedBins: hawk.WideOut[hawk.Scalar]):
    hawk.scatter(bins, edge="unchecked")[key] += value
    hawk.scatter(orderedBins, contract="ordered", edge="unchecked")[key] += value


@hawk.kernel
def sampleSums(x: hawk.Scalar, total: Mutable[hawk.Scalar], ordered: Mutable[hawk.Scalar],
               compensated: Mutable[hawk.Scalar], least: Mutable[hawk.Scalar], greatest: Mutable[hawk.Scalar],
               average: Mutable[hawk.Scalar]):
    total = x + hawk.sum(x)
    ordered = x + hawk.sum(x, contract="ordered")
    compensated = x + hawk.sum(x, contract="compensated")
    least = x + hawk.min(x)
    greatest = x + hawk.max(x)
    average = x + hawk.mean(x)


@hawk.kernel
def sampleTotals(x: hawk.Scalar, total: Mutable[hawk.Scalar], ordered: Mutable[hawk.Scalar],
                 compensated: Mutable[hawk.Scalar], least: Mutable[hawk.Scalar], greatest: Mutable[hawk.Scalar]):
    total = hawk.sum(x)
    ordered = hawk.sum(x, contract="ordered")
    compensated = hawk.sum(x, contract="compensated")
    least = hawk.min(x)
    greatest = hawk.max(x)


@hawk.kernel
def sampleWinners(x: hawk.Scalar, least: Mutable[hawk.Scalar], leastAt: Mutable[hawk.Scalar],
                  greatest: Mutable[hawk.Scalar], greatestAt: Mutable[hawk.Scalar]):
    least, leastAt = hawk.min(x, with_index=True)
    greatest, greatestAt = hawk.max(x, with_index=True)


TWINS = {"samplePlace": samplePlace, "finishAbove": finishAbove, "sampleSums": sampleSums,
         "scatterTotals": scatterTotals, "sampleTotals": sampleTotals, "sampleWinners": sampleWinners}


def declaration(role: str, name: str, dtype: str):
    """The hawk declaration of one plane of a raised kernel, from its report line."""
    if role == "plane_in":
        return decl.Plane("in", hawk.Index if dtype == "index" else hawk.Scalar)
    if role == "plane_out":
        return hawk.WideOut[hawk.Scalar]
    if role == "terminated":
        return Terminated
    if role == "mutable":
        return Mutable[hawk.Index if dtype == "i32" else hawk.Scalar]
    raise SystemExit(f"{name}: no declaration for role {role}")


def raised(directory: str, name: str, without: tuple = ()) -> Kernel:
    """The kernel hawk makes of a raised IR document and its plane report; `without` names planes left out, with the sinks
    that write them."""
    out = here / "out" / directory
    roots = _ir.new_context().load((out / f"physics_{name}.ir").read_text())
    planes = {}
    for line in (out / f"physics_{name}.planes").read_text().splitlines():
        role, plane, dtype, *_ = line.split()
        if plane not in without:
            planes[plane] = declaration(role, plane, dtype)
    roots = [root for root in roots if root.field_text("name") not in without]
    return Kernel(f"{name}_raised", tuple(roots), with_corrections((out / f"physics_{name}.planes"), planes))


def ordered_refusal(directory: str, name: str, arguments: dict) -> str:
    """The line of a kernel that stores a sum of every sample under the ordered contract: a left fold in sample order, which the
    host text does not write, so building the kernel is refused by name."""
    try:
        hawk.deploy(raised(directory, name), targets=("host",))(**arguments)
    except Exception as refusal:  # the refusal is hawk's error; its type is not what is checked
        wanted = f"{name}_raised: a sum of every sample stored to a cell with contract 'ordered' is not written for the host text"
        return f"{name} ordered sum: {'refused by name' if wanted in str(refusal) else 'refused with ANOTHER message'}"
    return f"{name} ordered sum: BUILT"


def sample_values() -> list[str]:
    """samplePlace on ten samples: the oracle is `np.arange`, and the sample count."""
    index, position, count = (np.zeros(SAMPLES, dtype=np.int32) for _ in range(3))
    hawk.deploy(raised("samples_driver", "samplePlace"), targets=("host",))(index=index, position=position, count=count)
    same = (np.array_equal(index, np.arange(SAMPLES)) and np.array_equal(position, np.arange(SAMPLES))
            and np.array_equal(count, np.full(SAMPLES, SAMPLES)))
    return [f"samplePlace: index, position and count {'equal' if same else 'DIFFER from'} the reference"]


def finish_values() -> list[str]:
    """finishAbove on random inputs, some samples already finished: a finished sample is left alone,
    the others get twice their value, and the mask gains the samples whose result is above three
    (the NumPy reference)."""
    x = RNG.uniform(-1.0, 3.0, size=SAMPLES)
    before = np.arange(SAMPLES) % 3 == 0
    y, mask = np.zeros(SAMPLES), before.copy()
    hawk.deploy(raised("finish_driver", "finishAbove"), targets=("host",))(x=x, y=y, terminated=mask)
    want_y = np.where(before, 0.0, 2.0 * x)
    want_mask = before | (np.where(before, 0.0, 2.0 * x) > 3.0)
    same = np.array_equal(y, want_y) and np.array_equal(mask, want_mask)
    return [f"finishAbove: result and mask {'equal' if same else 'DIFFER from'} the reference"]


def summed(name: str, got, want, magnitude: float) -> str:
    """One report line: the worst difference from the reference against `EPS * magnitude`."""
    limit = EPS * magnitude
    difference = float(np.max(np.abs(np.asarray(got) - want)))
    state = "within the bound" if difference <= limit else "OUTSIDE the bound"
    return f"{name}: worst difference {difference:.3g}, bound {limit:.3g}: {state}"


def sum_values() -> list[str]:
    """sampleSums on random inputs: each output is the sample's value plus a reduction over all the samples.
    The oracle is NumPy over the whole input. The minimum and the maximum are exact. Adding n values in any
    order differs from the exact sum by at most n - 1 roundings, each at most one epsilon of the sum of the
    magnitudes; the final addition of the sample's value is one more, of at most the magnitude again. The
    mean is that sum with n divisions of terms n times smaller on top: within two epsilon of the sum of the
    magnitudes, and the final addition is one more."""
    x = RNG.normal(size=SAMPLES)
    outputs = {name: np.zeros(SAMPLES) for name in ("total", "ordered", "compensated", "least", "greatest", "average")}
    lines = [ordered_refusal("sums_driver", "sampleSums", {"x": x, **outputs})]
    outputs.pop("ordered")
    hawk.deploy(raised("sums_driver", "sampleSums", without=("ordered",)), targets=("host",))(x=x, **outputs)
    magnitude = np.abs(x).sum()
    for name in ("total", "compensated"):
        lines.append(summed(f"sampleSums {name}", outputs[name], x + x.sum(), (SAMPLES + 2) * magnitude))
    lines.append(summed("sampleSums average", outputs["average"], x + x.mean(), 3.0 * magnitude))
    for name, want in (("least", x + x.min()), ("greatest", x + x.max())):
        lines.append(f"sampleSums {name}: {'equal' if np.array_equal(outputs[name], want) else 'DIFFER from'} the reference")
    return lines


def total_values() -> list[str]:
    """sampleTotals on random inputs: each plane is a cell of one value, the reduction over all the samples;
    the ordered sum is refused by name on the host and the other two are equal in kind. The oracle is NumPy's sum; the bound is
    that of `sum_values` for the sum alone; the minimum and the maximum are exact."""
    x = RNG.normal(size=SAMPLES)
    outputs = {name: np.zeros(1) for name in ("total", "ordered", "compensated", "least", "greatest")}
    lines = [ordered_refusal("totals_driver", "sampleTotals", {"x": x, **outputs})]
    outputs.pop("ordered")
    hawk.deploy(raised("totals_driver", "sampleTotals", without=("ordered",)), targets=("host",))(x=x, **outputs)
    magnitude = np.abs(x).sum()
    lines += [summed(f"sampleTotals {name}", outputs[name], np.full(1, x.sum()), (SAMPLES + 1) * magnitude)
              for name in ("total", "compensated")]
    for name, want in (("least", x.min()), ("greatest", x.max())):
        lines.append(f"sampleTotals {name}: {'equal' if np.array_equal(outputs[name], np.full(1, want)) else 'DIFFER from'} the reference")
    return lines


def winner_values() -> list[str]:
    """sampleWinners on inputs with a tie for both extremes and a NaN sample, against NumPy (the oracle): the
    value and the first sample that holds it, the NaN sample never winning (`np.nanmin`, `np.nanargmin`); a
    plane of nothing but NaN has no winner, and the index is then the number of samples."""
    x = RNG.normal(size=SAMPLES)
    x[3], x[7] = x.min() - 1.0, x.min() - 1.0
    x[2], x[5] = x.max() + 1.0, x.max() + 1.0
    x[0] = np.nan
    lines = []
    for what, plane, wants in (
        ("ties and a NaN", x, (np.nanmin(x), np.nanargmin(x), np.nanmax(x), np.nanargmax(x))),
        ("only NaN", np.full(SAMPLES, np.nan), (np.nan, SAMPLES, np.nan, SAMPLES)),
    ):
        outputs = [np.zeros(1) for _ in range(4)]
        hawk.deploy(raised("winners_driver", "sampleWinners"), targets=("host",))(plane, *outputs)
        got = [float(o[0]) for o in outputs]
        same = all(g == w or (np.isnan(g) and np.isnan(w)) for g, w in zip(got, wants))
        lines.append(f"sampleWinners {what}: {'equal' if same else 'DIFFER from'} the reference")
    return lines


def scatter_values() -> list[str]:
    """scatterTotals on random keys: both planes against `np.add.at`, the oracle. The adds that meet at
    one bin differ from the exact sum by at most n - 1 roundings of a partial sum, each at most one epsilon
    of that bin's sum of magnitudes (n values at most)."""
    bins_count = 4
    key = RNG.integers(0, bins_count, size=SAMPLES * 4).astype(np.int32)
    value = RNG.normal(size=key.size)
    want, magnitude = np.zeros(bins_count), np.zeros(bins_count)
    np.add.at(want, key, value)
    np.add.at(magnitude, key, np.abs(value))
    bins, ordered = np.zeros(bins_count), np.zeros(bins_count)
    hawk.deploy(raised("scatter_driver", "scatterTotals"), targets=("host",))(key=key, value=value, bins=bins, orderedBins=ordered)
    return [summed("scatterTotals bins", bins, want, key.size * magnitude.max()),
            summed("scatterTotals orderedBins", ordered, want, key.size * magnitude.max())]


DIRECTORIES = {"samplePlace": "samples_driver", "finishAbove": "finish_driver", "sampleSums": "sums_driver",
               "scatterTotals": "scatter_driver", "sampleTotals": "totals_driver", "sampleWinners": "winners_driver"}

if __name__ == "__main__":
    for name, twin in TWINS.items():
        same = _ir.digest(twin.walk) == _ir.digest(raised(DIRECTORIES[name], name).walk)
        print(f"digest {name} equal {same}")
    print("\n".join(sample_values() + finish_values() + sum_values() + total_values() + winner_values() + scatter_values()))
