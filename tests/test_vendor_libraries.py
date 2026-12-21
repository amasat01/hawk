# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""With the vendor wheels installed beside the cuda backend, the card's runtime compiler, transform and matrix product load from them.

A backend installed from its wheel sits in ``site-packages/aerie_cuda``; the vendor wheels (``nvidia-cuda-nvrtc``, ``nvidia-cufft``,
``nvidia-cublas``) put their libraries in ``site-packages/nvidia/<package>/lib``. The rule is: those first, then the loader's path.
Each row runs a fresh interpreter, uses the library, and reads the files the process has mapped (``/proc/self/maps``): the oracle is
the path of the mapped library, together with the value of the result against NumPy."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

#: the program each row runs: it uses one library, then prints the mapped library files of its family and the result's error
SCRIPT = """
import atexit, re, sys
# on every exit, a failed one included: the driver and runtime files the process mapped, so a red names the libraries it loaded
atexit.register(lambda: print("LOADED", *sorted({m.group(0) for m in re.finditer(r"/\\S*libcuda(?:rt)?[.]so\\S*", open("/proc/self/maps").read())}), file=sys.stderr))
import cupy
import numpy as np
import hawk

family = sys.argv[1]
if family == "nvrtc":
    @hawk.kernel
    def double(x: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
        y = x * 2.0
    x, y = cupy.arange(8.0), cupy.zeros(8)
    double(x, y=y)
    error = float(np.abs(cupy.asnumpy(y) - 2.0 * np.arange(8.0)).max())
elif family == "cufft":
    y = np.arange(24.0).reshape(4, 6) ** 0.5
    got = cupy.asnumpy(hawk.fft.r2c(cupy.asarray(y)))
    error = float(np.abs(got[..., 0] + 1j * got[..., 1] - np.fft.rfftn(y)).max())
else:
    a, b = np.arange(12.0).reshape(3, 4), np.arange(20.0).reshape(4, 5)
    error = float(np.abs(cupy.asnumpy(hawk.matmul(cupy.asarray(a), cupy.asarray(b))) - a @ b).max())
mapped = sorted({m.group(0) for m in re.finditer(r"/\\S*lib" + family + r"\\S*", open("/proc/self/maps").read())})
print("ERROR", error)
print("MAPPED", *mapped)
"""

#: the vendor package of each library family, and the loader name's stem
FAMILIES = {"nvrtc": "cuda_nvrtc", "cufft": "cufft", "cublas": "cublas"}


def _without_toolkits(loader_path: str) -> str:
    """``loader_path`` (an ``LD_LIBRARY_PATH``) without the folders that hold a library of a family the rows load: a toolkit's
    folder would be found before the vendor wheels. A folder that holds only the driver (``libcuda.so.1``) stays: on some
    machines the loader finds the driver only through this path."""
    kept = [
        folder
        for folder in loader_path.split(os.pathsep)
        if folder
        and not any(any(Path(folder).glob(f"lib{family}.so*")) for family in FAMILIES)
    ]
    return os.pathsep.join(kept)


def test_the_loader_path_of_a_row_keeps_the_driver_and_drops_a_toolkit(tmp_path):
    toolkit, driver, both = tmp_path / "toolkit", tmp_path / "driver", tmp_path / "both"
    for folder, files in (
        (toolkit, ["libcublas.so.12"]),
        (driver, ["libcuda.so.1"]),
        (both, ["libcuda.so.1", "libnvrtc.so.12"]),
    ):
        folder.mkdir()
        for name in files:
            (folder / name).touch()
    given = os.pathsep.join(
        [str(toolkit), "", str(driver), str(both), str(tmp_path / "absent")]
    )
    assert _without_toolkits(given) == os.pathsep.join(
        [str(driver), str(tmp_path / "absent")]
    )
    assert _without_toolkits("") == ""


def _site_packages() -> Path:
    """The folder the cuda backend's folder sits in when it was installed from its wheel."""
    import _aerie

    return Path(_aerie.__file__).resolve().parent


@pytest.mark.gpu
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_library_of_a_vendor_wheel_beside_the_backend_is_the_one_loaded(family):
    site = _site_packages()
    if not (site / "aerie_cuda").is_dir():
        pytest.skip(f"the cuda backend is not installed from its wheel in {site}: there is no folder for the vendor wheels beside it")
    if not (site / "nvidia" / FAMILIES[family] / "lib").is_dir():
        pytest.skip(f"the vendor wheel nvidia/{FAMILIES[family]} is not installed beside the cuda backend (the cuda12 and cuda13 extras bring it)")
    # no nvcc and no toolkit root: the runtime compiler (nvrtc) is the device compiler, and the loader finds only what is installed
    # and the driver
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CUDA_PATH", "HAWK_NVCC", "HAWK_DEVICE_COMPILER")
    }
    env["LD_LIBRARY_PATH"] = _without_toolkits(env.get("LD_LIBRARY_PATH", ""))
    env["PATH"] = os.pathsep.join(d for d in env.get("PATH", "").split(os.pathsep) if not (Path(d) / "nvcc").exists())
    done = subprocess.run([sys.executable, "-c", SCRIPT, family], capture_output=True, text=True, env=env, check=False)
    assert done.returncode == 0, (
        f"LD_LIBRARY_PATH of the row: {env['LD_LIBRARY_PATH']!r}\n{done.stderr[-2000:]}"
    )
    lines = dict(line.split(" ", 1) for line in done.stdout.splitlines() if line.startswith(("ERROR", "MAPPED")))
    assert float(lines["ERROR"]) < 1e-9
    mapped = lines["MAPPED"].split()
    assert mapped, f"no lib{family} file is mapped by the process"
    wheel = (site / "nvidia" / FAMILIES[family] / "lib").resolve()
    assert all(Path(path).resolve().is_relative_to(wheel) for path in mapped), (
        wheel,
        mapped,
    )

