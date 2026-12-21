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
    "reduce comp=": "there is no companion plane; contract=\"compensated\" (the default) keeps the partial error inside "
                    "the reduction",
    "reverse returns=": "gradients are NumPy arrays on the host: convert one with hawk.to_numpy(gradient)",
    "primitive": "hawk.primitive is gone: @hawk.function(name=..., jvp=..., vjp=...) takes the same rules",
    "lane_position": "hawk.lane_position is gone: it is hawk.sample_position()",
    "raw_device": "hawk.raw_device is gone: a body in your own text for each target is "
                  "hawk.native(name, reads=..., returns=..., text={{target: body}})",
    "RawBlock": "hawk.RawBlock is gone: a body in your own text for each target is "
                "hawk.native(name, reads=..., returns=..., text={{target: body}})",
    "Kind lanes=": "Kind({slug!r}): lanes= is now samples=: Kind(..., samples=IndexSet()) runs the samples the set lists",
    "Kernel.lane_space": "Kernel.lane_space is now Kernel.sample_space",
    "Artifact.entries": "Artifact.entries is gone: whether the store answered the build is Artifact.hit (and Bundle.hit), its "
                        "compile time per target is Artifact.seconds, the compiler's warnings Artifact.complaint, and "
                        "what the build made of the unit for each target is Artifact.description['targets'][target]",
    "hawk.artifact.Entry": "hawk.artifact.Entry is gone: whether the store answered a build is Artifact.hit (and Bundle.hit), "
                           "its compile time per target is Artifact.seconds, the compiler's warnings Artifact.complaint, "
                           "and what it made for each target is Artifact.description['targets'][target]",
    "dispatch kind=": "the selector of dispatch is index: write dispatch(index, branches)",
    "ext.SinkPolicy": "hawk.ext.SinkPolicy is now hawk.ext.SinkContract",
    "ext.sink_policy": "hawk.ext.sink_policy is now hawk.ext.sink_contract",
    "ext.SINK_POLICIES": "hawk.ext.SINK_POLICIES is now hawk.ext.SINK_CONTRACTS",
    "sink banded": "the sink contract 'banded' is now spelled 'emulated'",
    "graph target options": "a graph runs where its arrays live: place them with hawk.asarray(device=), or choose targets "
                            "and dispatch per kernel with hawk.deploy(targets=, dispatch=)",
})

#: the retired forms that were names of the package: asking the package for one of them raises its sentence.
RETIRED_NAMES = ("Accum", "Reduce", "all_samples", "primitive", "lane_position", "raw_device", "RawBlock")


#: the retired names of hawk.ext: asking the module for one of them raises its sentence.
RETIRED_EXT_NAMES = ("SinkPolicy", "sink_policy", "SINK_POLICIES")


def refuse_retired(form: str, **names: object) -> NoReturn:
    """Raise :class:`~hawk.errors.HawkError` with the sentence of ``form``, its fields filled from ``names``."""
    raise HawkError(RETIRED[form].format(**names))
