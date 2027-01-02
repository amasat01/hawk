# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The kernels the C target does not write yet are refused by name, each by the message that names the missing kind.

Each row turns red when its kind is written: the row is then restated as a value test against the host build's bytes and NumPy,
like the rows of ``test_embedded_bit_identity``.
"""

from __future__ import annotations

import _kernels as K
import pytest

from hawk.embedded import export
from hawk.errors import HawkError


def _refused(kernel, tmp_path, cache_dir, mode="float64"):
    with pytest.raises(HawkError) as refusal:
        export(kernel, tmp_path, precision=mode, cache_dir=cache_dir)
    return str(refusal.value)


def test_a_vector_built_by_a_body_kind_is_refused_naming_its_op_kind(tmp_path, cache_dir):
    assert "does not write the op kind as_vec3" in _refused(K.as_body, tmp_path, cache_dir)
