# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Every digest hawk computes is one a restricted Python still offers.

A Python built in FIPS mode refuses ``md5`` and ``sha1``; a key hashed with one of
them would stop a kernel from tracing there. The reference is the list of the
approved hash functions (SHA-2 and SHA-3), stated here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import hawk

#: the hash functions of ``hashlib`` approved for a restricted build
APPROVED = {"sha224", "sha256", "sha384", "sha512", "sha3_224", "sha3_256", "sha3_384", "sha3_512"}


def _digest_uses():
    """``(file, line, name)`` of every ``hashlib.<name>`` hawk reads, and of every ``hashlib`` name it imports."""
    root = Path(hawk.__file__).parent
    for path in sorted(root.rglob("*.py")):
        rel = str(path.relative_to(root))
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "hashlib":
                yield rel, node.lineno, node.attr
            elif isinstance(node, ast.ImportFrom) and node.module == "hashlib":
                for alias in node.names:
                    yield rel, node.lineno, alias.name


def test_hawk_computes_digests_only_with_approved_hash_functions():
    uses = list(_digest_uses())
    assert uses, "the scan found no digest at all: it no longer sees how hawk hashes"
    refused = [f"{rel}:{line} hashlib.{name}" for rel, line, name in uses if name not in APPROVED]
    assert not refused, f"not available on a restricted Python: {refused}"
