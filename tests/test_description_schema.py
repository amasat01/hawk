# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A unit description keeps its vector-width record and, where the schema file is at hand, validates against it.

The schema is a data file of the raptor source tree (``$HAWK_RAPTOR_SRC``, as the rest of the suite finds it);
``$HAWK_SIDECAR_SCHEMA`` names another file instead. No Python package of that tree is imported for it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _unit_sidecar import sidecar_of_kernel

import hawk
from hawk import Grid, Scalar, Vector

pytest.importorskip("_aerie")


@hawk.kernel
def _flat(x: Scalar, v: Vector[3]) -> Scalar:
    return x * v[0] * v[1] + v[2]


@hawk.kernel(compact_by=8)
def _grid(grid: Grid["channel", "sample":8], x: Scalar) -> Scalar:
    return x * 2.0


def _sidecar(kernel):
    return sidecar_of_kernel(kernel, fmt="host", precision="float64")


@pytest.mark.parametrize("kernel", [_flat, _grid], ids=["flat", "grid"])
def _schema_file() -> Path:
    named = os.environ.get("HAWK_SIDECAR_SCHEMA")
    if named:
        return Path(named)
    return (
        Path(os.environ.get("HAWK_RAPTOR_SRC", ""))
        / "docs/schemas/description-v2.schema.json"
    )


@pytest.mark.parametrize("kernel", [_flat, _grid], ids=["flat", "grid"])
def test_the_description_satisfies_the_schema(kernel):
    schema = _schema_file()
    if not schema.is_file():
        pytest.skip(
            f"the description schema file {schema} is absent: this run has no raptor source tree "
            "($HAWK_RAPTOR_SRC) and names no file in $HAWK_SIDECAR_SCHEMA"
        )
    import jsonschema  # the test extra installs it: absent here is an error

    jsonschema.validate(_sidecar(kernel), json.loads(schema.read_text()))


def test_slot_shapes_state_the_value_shape_of_the_vector_input_only():
    meta = _sidecar(_flat)
    assert meta["slot_shapes"]["v"] == [3] and meta["arg_widths"]["v"] == 3
    assert [] == [n for n, shape in _sidecar(_grid)["slot_shapes"].items() if shape]
