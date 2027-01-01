# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The forms of the authoring surface that no longer exist, each with the sentence that names its replacement.

Every refusal of a retired form reads its words here, so a form has one sentence wherever it is met. A sentence may hold
``{name}`` fields that the place of refusal fills (:func:`refuse_retired`)."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import NoReturn

from .errors import HawkError

#: form -> the sentence naming its replacement.
RETIRED: Mapping[str, str] = MappingProxyType({
    "Accum": "Accum is gone: declare Mutable[\"bin\":n] and write "
             "hawk.scatter(bins)[key] += term in the body",
    "Reduce": "Reduce is gone: write total = hawk.sum(term) "
              "(or return it)",
    "all_samples": "hawk.all_samples is gone. all_samples(x).sum() is hawk.sum(x) "
                   "(max/min/mean the same; over=\"<axis>\" keeps the other sample axes); "
                   "all_samples(x)[mask].sum() is hawk.sum(x, where=mask); "
                   "all_samples(m).rows[0].sum() is hawk.sum(m.rows[0]); "
                   "all_samples(y)[key] += v is hawk.scatter(y)[key] += v; "
                   "all_samples(y)[mask] = v is y = m.where(mask, v, y); "
                   "all_samples(u)[i] is u.at(i)",
    "all_samples store": "line {line}: hawk.all_samples is gone: a store by key is hawk.scatter(y)[key] += v "
                         "(or = v), and a masked store keeps the old value where the mask is "
                         "false: y = m.where(mask, v, y)",
    "axis='samples'": "x.{op}(axis='samples') is gone: the {op} over every sample is "
                      "hawk.{op}(x), over some sample axes hawk.{op}(x, over=...)",
    "contract='or'": "{where}: contract='or' is gone: write hawk.scatter({name})[key] |= bits",
    "sink contribute": "{name!r}: write {name} = hawk.sum(v) (or hawk.max/min/mean)",
    "sink store": "{name!r}: write hawk.scatter({name})[key] += v (accumulate by key) or hawk.scatter({name})[key] = v "
                  "(store by key)",
    "mode 'enabled'": "switch a launch between replays with Graph.set_member_enabled, or route with mode='conditional'",
    "mode 'rebuild'": "route with mode='conditional'; a changed routing never needs a new recording",
    "reduce policy=": 'choose how a sum is added with contract=: "compensated" for the old "compensated" and "auto", '
                      '"fixed" for the old "ordered"',
    "reduce comp=": "there is no companion array; contract=\"compensated\" (the default) keeps the partial error inside "
                    "the reduction",
    "reverse policy=": 'choose how the sums over samples of a gradient are added with contract=: "compensated" for the '
                       'old "compensated" and "auto"; the library adds them in one compensated order, so the old "ordered" '
                       'has none',
    "reverse contract word": "{who}: contract={word!r} is a word of the old policy=: the library adds the sums over samples "
                             "of a gradient in one compensated order, contract='compensated'",
    "reverse returns=": "gradients are NumPy arrays on the host: convert one with hawk.to_numpy(gradient)",
    "primitive": "hawk.primitive is gone: @hawk.function(name=..., jvp=..., vjp=...) takes the same rules",
    "lane_position": "hawk.lane_position is gone: it is hawk.sample_position()",
    "raw_device": "hawk.raw_device is gone: a body in your own text for each target is "
                  "hawk.native(name, reads=..., returns=..., text={{target: body}})",
    "RawBlock": "hawk.RawBlock is gone: a body in your own text for each target is "
                "hawk.native(name, reads=..., returns=..., text={{target: body}})",
    "Kind lanes=": "Kind({slug!r}): lanes= is now samples=: Kind(..., samples=IndexSet()) runs the samples the set lists",
    "Kernel.lane_space": "Kernel.lane_space is now Kernel.sample_space",
    "Plan.run": "plan.run(...) is gone: a plan runs as a call, plan(...), with the same arguments",
    "planes attribute": "{owner}.planes is gone: the same arrays, by name, are {owner}.arrays",
    "reorder planes=": "the arrays to permute are arrays=, as in hawk.reorder(arrays, order)",
    "Kernel.planes": "Kernel.planes is gone: the declarations of the kernel's arrays, by name, are Kernel.arrays",
    "Kernel planes=": "the declarations of the kernel's arrays are arrays=, as in Kernel(name, sinks, arrays)",
    "geometry.PLANES": "hawk.geometry.PLANES is now hawk.geometry.ARRAYS: the names of the arrays a BVH binds, in order",
    "Edge.plane": "Edge.plane is now Edge.array: the array a hazard runs through, by name",
    "Staged plane axis": "the axis of a Staged buffer's components is array=, as in feat.at(array=p, sample=s)",
    "correction_name plane=": "the array corrected is array=, as in correction_name(array)",
    "Artifact.entries": "Artifact.entries is gone: whether the store answered the build is Artifact.hit (and Bundle.hit), its "
                        "compile time per target is Artifact.seconds, the compiler's warnings Artifact.complaint, and "
                        "what the build made of the unit for each target is Artifact.description['targets'][target]",
    "hawk.artifact.Entry": "hawk.artifact.Entry is gone: whether the store answered a build is Artifact.hit (and Bundle.hit), "
                           "its compile time per target is Artifact.seconds, the compiler's warnings Artifact.complaint, "
                           "and what it made for each target is Artifact.description['targets'][target]",
    "hawk.artifact.build one kernel": "{name} is gone: hawk.build(kernel, directory) builds one kernel; its unit is "
                                      "hawk.build(kernel, directory).artifacts[0], and .artifacts holds every unit when "
                                      "the kernel runs as several or is built with reverse=True or record=True",
    "hawk.artifact.build_bundle": "hawk.artifact.build_bundle is now hawk.build: it builds one or more kernels into one "
                                  "library",
    "build record window": "{who}: record= is True or False; the steps a recorded run keeps are window=: write "
                           "record=True, window={window!r}",
    "backends.reset_store": "hawk.backends.reset_store is gone: emptying the build store is hawk.artifact.reset(cache_dir)",
    "graph_builder.make_builder": "hawk.graph_builder.make_builder is gone: a builder or a block is a function decorated "
                                  "@hawk.Graph.builder",
    "build setting keyword": "{key} is a build setting: pass settings=hawk.build_settings.BuildSettings({key}=...)",
    "runtime.through_door": "hawk.runtime.through_door is gone: every call of hawk raises a refusal of the runtime as hawk.HawkError",
    "streams.door_in_scope": "hawk.streams.door_in_scope is gone: hawk.streams.in_scope says whether a stream is in scope, and a launch runs on the stream in scope",
    "backends.place": "hawk.backends.place is now hawk.backends.device: it reads the device a text names",
    "dispatch kind=": "the selector of dispatch is index: write dispatch(index, branches)",
    "ext.SinkPolicy": "hawk.ext.SinkPolicy is now hawk.ext.SinkContract",
    "ext.sink_policy": "hawk.ext.sink_policy is now hawk.ext.sink_contract",
    "ext.SINK_POLICIES": "hawk.ext.SINK_POLICIES is now hawk.ext.SINK_CONTRACTS",
    "ext.listed_lanes": "hawk.ext.listed_lanes is gone: the samples a kind runs are its index set, Kind.samples",
    "ext.check_lane_set": "hawk.ext.check_lane_set is gone: a build refuses, by name, a derivative whose kind runs other "
                          "samples than the kernel it differentiates",
    "precision keyword": "the precision is precision=: 'float64', 'float32' (or any NumPy spelling of them) or 'emulated'",
    "precision banded": "{who}: precision='banded' is now precision='emulated'",
    "banded_pack": "hawk.banded_pack is now hawk.emulated_pack: the emulated cells of float64 values",
    "banded_unpack": "hawk.banded_unpack is now hawk.emulated_unpack: the float64 values of emulated cells",
    "sink banded": "the sink contract 'banded' is now spelled 'emulated'",
    "math.select": "hawk.math.select is gone: the choice between two values by a condition is hawk.math.where(cond, a, b)",
    "math.vsum": "hawk.math.vsum is gone: the sum of a vector's components is v.sum() or hawk.math.sum(v)",
    "math.land": "hawk.math.land is gone: it is hawk.math.logical_and",
    "math.lor": "hawk.math.lor is gone: it is hawk.math.logical_or",
    "math.lnot": "hawk.math.lnot is gone: it is hawk.math.logical_not",
    "math.arg": "hawk.math.arg is gone: the phase of a complex pair is hawk.math.angle",
    "math.real": "hawk.math.real is gone: the cast to the kernel's floating type is hawk.math.floating",
    "math.lu": "hawk.math.lu is gone: the LU factorisation is hawk.math.lu_factor (read by hawk.math.lu_solve)",
    "math.absolute": "hawk.math.absolute is gone: it is hawk.math.abs",
    "math.power": "hawk.math.power is gone: it is hawk.math.pow",
    "Record": "hawk.Record is now hawk.Fields: Fields(pos=Vector[3], mass=Scalar) names a group of per-sample arrays",
    "empty": "hawk.empty is gone: a new array is hawk.zeros(shape, dtype, device=)",
    "BufferRequirementError": "hawk.BufferRequirementError is spelled hawk.errors.BufferRequirementError, beside every "
                                   "other exception class of hawk",
    "layout component": "{who}.function(layout={word!r}) is now layout={new!r}: arrays are (width, n)",
    "layout sample": "{who}.function(layout={word!r}) is now layout={new!r}: arrays are (n, width)",
    "graph target options": "a graph runs where its arrays live: place them with hawk.asarray(device=), or choose targets "
                            "and dispatch per kernel with hawk.deploy(targets=, dispatch=)",
})

#: the retired forms that were names of the package: asking the package for one of them raises its sentence.
RETIRED_NAMES = ("Accum", "Reduce", "all_samples", "primitive", "lane_position", "raw_device", "RawBlock",
                 "Record", "banded_pack", "banded_unpack", "empty", "BufferRequirementError")


#: the retired names of hawk.ext: asking the module for one of them raises its sentence.
RETIRED_EXT_NAMES = ("SinkPolicy", "sink_policy", "SINK_POLICIES", "listed_lanes", "check_lane_set")


#: the names of hawk.artifact that built one kernel; each is refused with the row "hawk.artifact.build one kernel".
RETIRED_ONE_KERNEL_BUILDS = ("build", "build_one")


#: the retired names of hawk.math: asking the module for one of them raises its sentence.
RETIRED_MATH_NAMES = ("select", "vsum", "land", "lor", "lnot", "arg", "real", "lu", "absolute", "power")


def refuse_retired(form: str, **names: object) -> NoReturn:
    """Raise :class:`~hawk.errors.HawkError` with the sentence of ``form``, its fields filled from ``names``."""
    raise HawkError(RETIRED[form].format(**names))
