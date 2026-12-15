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
                   "(max/min/mean the same; over=\"<axis>\" keeps the other lane axes); "
                   "all_samples(x)[mask].sum() is hawk.sum(x, where=mask); "
                   "all_samples(m).rows[0].sum() is hawk.sum(m.rows[0]); "
                   "all_samples(y)[key] += v is hawk.scatter(y)[key] += v; "
                   "all_samples(y)[mask] = v is y = m.where(mask, v, y); "
                   "all_samples(u)[i] is u.at(i)",
    "all_samples store": "line {line}: hawk.all_samples is gone: a store by key is hawk.scatter(y)[key] += v "
                         "(or = v), and a masked store keeps the old value where the mask is "
                         "false: y = m.where(mask, v, y)",
    "axis='samples'": "x.{op}(axis='samples') is gone: the {op} over every lane is "
                      "hawk.{op}(x), over some lane axes hawk.{op}(x, over=...)",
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
    "graph target options": "a graph runs where its arrays live: place them with hawk.asarray(device=), or choose targets "
                            "and dispatch per kernel with hawk.deploy(targets=, dispatch=)",
})

#: the retired forms that were names of the package: asking the package for one of them raises its sentence.
RETIRED_NAMES = ("Accum", "Reduce", "all_samples")


def refuse_retired(form: str, **names: object) -> NoReturn:
    """Raise :class:`~hawk.errors.HawkError` with the sentence of ``form``, its fields filled from ``names``."""
    raise HawkError(RETIRED[form].format(**names))
