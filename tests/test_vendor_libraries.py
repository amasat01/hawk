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

pytestmark = pytest.mark.gpu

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


def _site_packages() -> Path:
    """The folder the cuda backend's folder sits in when it was installed from its wheel."""
    import _aerie

    return Path(_aerie.__file__).resolve().parent


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_library_of_a_vendor_wheel_beside_the_backend_is_the_one_loaded(family):
    site = _site_packages()
    if not (site / "aerie_cuda").is_dir():
        pytest.skip(f"the cuda backend is not installed from its wheel in {site}: there is no folder for the vendor wheels beside it")
    if not (site / "nvidia" / FAMILIES[family] / "lib").is_dir():
        pytest.skip(f"the vendor wheel nvidia/{FAMILIES[family]} is not installed beside the cuda backend (the cuda12 and cuda13 extras bring it)")
    # no nvcc and no toolkit root: the runtime compiler (nvrtc) is the device compiler, and the loader finds only what is installed
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_PATH", "HAWK_NVCC", "HAWK_DEVICE_COMPILER", "LD_LIBRARY_PATH")}
    env["PATH"] = os.pathsep.join(d for d in env.get("PATH", "").split(os.pathsep) if not (Path(d) / "nvcc").exists())
    done = subprocess.run([sys.executable, "-c", SCRIPT, family], capture_output=True, text=True, env=env, check=False)
    assert done.returncode == 0, f"LD_LIBRARY_PATH of the test (the row runs without it): {os.environ.get('LD_LIBRARY_PATH')}\n{done.stderr[-2000:]}"
    lines = dict(line.split(" ", 1) for line in done.stdout.splitlines() if line.startswith(("ERROR", "MAPPED")))
    assert float(lines["ERROR"]) < 1e-9
    mapped = lines["MAPPED"].split()
    assert mapped, f"no lib{family} file is mapped by the process"
    assert all(str(site / "nvidia") in path for path in mapped), mapped

