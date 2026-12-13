# The build cache

A build asks each backend to compile your kernels. The backend keeps what it built, so a second build of the same request runs no compiler.

## What is cached

One entry per built unit. Its key covers everything the unit is made of: the kernels (name, traced body, declarations, kind, settings), the scalar mode, and, for each target, what the backend states for this machine: the compile command with its flags and defines, the identity of each tool, the optimisation level and the options. The same request on the same machine is the same entry, and a default you state is the same entry as one you leave out. Change a kernel's body, the scalar type, a compiler flag or the compiler itself and you get another entry; the old one stays until you clear the cache.

## Where

`$HAWK_CACHE_DIR`, else `$XDG_CACHE_HOME/hawk`, else `~/.cache/hawk`. `hawk.artifact.default_cache_dir()` returns the folder in force, and `cache_dir=` on `hawk.build` and `hawk.deploy` names another. Several processes may share one folder: a unit is published whole, and a process that finds it already published uses it. Read nothing from inside the folder; its layout belongs to the backends.

## A second build runs no compiler

```python
import shutil
import tempfile
from pathlib import Path

import hawk
from hawk import artifact


@hawk.kernel
def affine(x: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
    y = 2.0 * x + 1.0


cache = Path(tempfile.mkdtemp()) / "cache"


def build(name):
    with tempfile.TemporaryDirectory() as out:
        bundle = hawk.build([affine], Path(out) / name, targets=("host",), cache_dir=cache)
        return bundle.artifacts[0].entries["host"].hit, artifact.cache_stats(cache)["cpu"]["tool_runs"]


print(build("first"))    # (False, 3): a miss, the compiler ran
print(build("second"))   # (True, 3): a hit, the compiler ran no more
```

`entries["host"].hit` says whether the cache answered. `hawk.artifact.cache_stats(cache_dir)` returns, per backend, the counters `hits`, `misses`, `tool_runs` and `damaged`. `tool_runs` is the count of compiler and tool runs: it does not rise on a hit. The first build of a kernel logs one line at INFO level on the `hawk` logger; a build the cache answers logs nothing.

`hawk.deploy` builds through the same cache, so a repeat deploy of an unchanged kernel compiles nothing.

## Clear it

Delete the folder. The next build is a miss again:

```python
shutil.rmtree(cache)
print(build("third"))    # (False, 6): the compiler runs again
```

`hawk.artifact.reset(cache_dir)` zeroes each backend's counters and removes the C headers the embedded C backend keeps. It does not remove the host backend's built units: after `reset`, a repeat build is still a hit. To start from nothing, delete the folder.
