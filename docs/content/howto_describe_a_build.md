# Describe a build

Every build of a kernel comes with a description: a plain dict in which the backend states what it built, the type and
shape of every array, and what each target made of it. You can read it before you build, to check what a build would do,
and after, to see what it did. This page shows both. It runs on the CPU.

The kernel used throughout:

```python
import tempfile

import numpy as np

import hawk
from hawk import Mutable, Param, Scalar


@hawk.kernel
def g(x: Scalar, a: Param, b: Param) -> Scalar:
    return hawk.math.tanh(a * x + b)
```

## Before a build

`hawk.artifact.describe` returns `{kernel name: description}`. It runs no compiler, so it answers on a machine without
the tools, or without the GPU, of a target. With no `targets=` it describes every target a backend you installed
serves:

```python
described = hawk.artifact.describe([g])["g"]
print(sorted(described["targets"]))
print(described["precision"])
print(described["arg_dtypes"])
```

```text
['cuda', 'host']
float64
{'out': 'float64', 'x': 'float64', 'a': 'float64', 'b': 'float64'}
```

The `targets` member holds what each target states on its own, keyed by the target's id:

```python
print(described["targets"]["host"])
```

```text
{'entry': 'g_host', 'box': None, 'steps_reverse': None, 'facts': {'host_scratch_bytes': 0}, 'plan': {'host_scratch_bytes': 0}}
```

A target's `plan` holds the members that are its own: for that target they take the place of the top-level ones.

A derivative says what it is the derivative of. In the description of a reverse derivative, `gradient_of` maps each
gradient to its input and `cotangent_of` maps each seed to the output it seeds:

```python
g_vjp = hawk.Kernel("g_vjp", hawk.diff.vjp(g, wrt=("x",)))
described_vjp = hawk.artifact.describe([g_vjp], targets=("host",))["g_vjp"]
print(described_vjp["gradient_of"], described_vjp["cotangent_of"])
```

```text
{'bar_x': 'x'} {'bar_out': 'out'}
```

## After a build

`hawk.build` returns a bundle. Each of its `artifacts` is one built kernel, and its `description` has the same shape as
the one `describe` gave, so one reader serves both. The build adds what only a compile can know to each target's member,
such as the tools it used (`stated`), the figures of the compiled code (`figures`) and the compile time (`seconds`):

```python
bundle = hawk.build([g], tempfile.mkdtemp(), targets=("host",))
built = bundle.artifacts[0]
print(built.name, sorted(built.description["targets"]["host"]))
print(sorted(built.description["targets"]["host"]["stated"]["tools"]))
```

```text
g ['box', 'complaint', 'entry', 'facts', 'figures', 'format', 'measured', 'seconds', 'stated', 'steps_reverse']
['compiler']
```

## Stages, per target

A backend may run a kernel as several units, one after another. The target's `plan` then has `stages`, which
list the units in order: the kernel each one runs, the partial results (`cells`) it writes for the next one and the
ones it reads, and the `description` of its own unit. Below, `hawk.diff.param_planes(law)` is `law` reading its
shared values `k` and `b` from one-element arrays (see [Gradients, backward](tutorials/04_gradients_backward)). Every
sample adds to the gradient of those arrays, and the backend sums the samples' parts in a second stage:

```python
@hawk.kernel
def law(x: Scalar, k: Param, b: Param, y: Mutable[Scalar]):
    y = k * x * x + b * hawk.math.sin(x)


law_vjp = hawk.Kernel("law_vjp", hawk.diff.vjp(hawk.diff.param_planes(law), wrt=("x", "k", "b")))
described_law = hawk.artifact.describe([law_vjp], targets=("host", "cuda"))["law_vjp"]
for target in ("host", "cuda"):
    for stage in described_law["targets"][target]["plan"]["stages"]:
        print(target, stage["kernel"], "writes", stage["cells_out"], "reads", stage["cells_in"])
```

```text
host law_vjp writes ['cut0', 'cut1'] reads []
host law_vjp_2 writes [] reads ['cut0', 'cut1']
cuda law_vjp writes ['cut0', 'cut1'] reads []
cuda law_vjp_2 writes [] reads ['cut0', 'cut1']
```

A target whose `plan` lists no `stages` runs the kernel as one unit.

## Where next

- [Precision, settings and options](howto_precision_settings_options): the choices a description reflects.
- [Build, cache and work folders](howto_build_cache): where a build is kept and how to load it again.
- [Compiling](compiling): the description's other members, one by one.
