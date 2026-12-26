# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The user's target options: ``options={"<target id>.<key>": value}`` on the build entries.

hawk checks the shape and the target and hands the options, as plain data, to the backend that serves the target; the library
refuses a key it does not take."""

from __future__ import annotations

import dataclasses
import json

from . import backends
from .errors import HawkError

def plain(options) -> dict:
    """``options`` as plain data: a frozen dataclass value is given by its field names."""
    return {name: dataclasses.asdict(v) if dataclasses.is_dataclass(v) and not isinstance(v, type) else v
            for name, v in (options or {}).items()}


def check(options) -> None:
    """Refuse, with a sentence and before anything is lowered, an option not spelled ``<target id>.<key>``, one whose target no
    backend serves, or one whose value is not plain data."""
    for name, value in options.items():
        prefix, dot, key = name.partition(".")
        if not (dot and key):
            raise HawkError(f"option {name!r} must be spelled '<target id>.<key>'")
        backends.serving(prefix)
        canon(name, value)


def of_target(options, target: str) -> dict:
    """The options whose prefix names ``target``, by its id in any spelling or by its class word, prefix dropped."""
    return {key: v for k, v in options.items() for prefix, _, key in [k.partition(".")] if backends.exact_id(prefix) == target}


def canon(name: str, value) -> str:
    """The text of ``value`` as plain data: its ``json.dumps(sort_keys=True)``, a frozen dataclass by field name."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type) and value.__dataclass_params__.frozen:
        value = dataclasses.asdict(value)
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise HawkError(f"option {name!r}: a {type(value).__name__} is not plain data; "
                        f"give plain data or a frozen dataclass of plain data ({e})") from None
