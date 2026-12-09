# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The two builds of one host unit are two shapes, and each states which one it is.

``test_host_interchange.py`` shows the two builds are byte-identical in their results; that proves nothing if both are the same
program. These rows show they are not: the default build runs tiles of lanes (it exports its tile width and writes the tile
rule it followed), the build with the macro off runs the per-sample loop (its exported tile is zero).
"""

from __future__ import annotations

from test_host_interchange import KERNELS, _exported_tile, shapes  # noqa: F401  (the module's own twin builds)

#: Lanes per vector register line of the tile the rule picks: the tile is a multiple of it.
TILE_MULTIPLE = 64


def test_the_two_builds_are_the_two_shapes(shapes):  # noqa: F811
    for name in KERNELS:
        tile = _exported_tile(shapes["interchanged"], name)
        assert tile > 0 and tile % TILE_MULTIPLE == 0, (name, tile)
        assert _exported_tile(shapes["plain"], name) == 0, name
        text = (shapes["interchanged"].directory / f"{name}.cpp").read_text()
        assert "#if HAWK_HOST_INTERCHANGE" in text
        assert f"constexpr aether::offset_t hawk_tile = {tile};" in text
        assert "// hawk host tile rule: tile=" in text
