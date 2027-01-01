# Precision, settings and options

A build takes three kinds of choice. `precision=` says what type the real numbers of a kernel are. `settings=` steers how
the code is generated. `options=` passes a choice to the backend of one target. This page shows each one. It runs on
the CPU; the GPU lines are marked.

The kernel used throughout:

```python
import tempfile

import numpy as np

import hawk
from hawk import Param, Scalar


@hawk.kernel
def g(x: Scalar, a: Param, b: Param) -> Scalar:
    return hawk.math.tanh(a * x + b)
```

## Precision

`precision=` is `"float64"` (the default), `"float32"` or, for a GPU, `"emulated"`. It is given to `hawk.deploy` or
`hawk.build`, and every real array of the kernel then has that type:

```python
g32 = hawk.deploy(g, precision="float32", targets=("host",))
y = g32(np.linspace(-1.0, 1.0, 5, dtype=np.float32), 2.0, 0.5)
print(y, y.dtype)
```

```text
[-0.90514827 -0.46211717  0.46211717  0.90514827  0.9866143 ] float32
```

An array of another type is refused, not converted, so a copy never happens behind your back:

```python
try:
    g32(np.linspace(-1.0, 1.0, 5), 2.0, 0.5)
except hawk.HawkError as refusal:
    print(refusal)
```

```text
kernel 'g': argument 'x': expected dtype float32, got float64 — pass np.asarray(x, dtype=np.float32)
```

`"emulated"` is for GPUs with little or no float64 hardware: each value carries about double precision as three
single-precision parts, stored in one 8-byte cell. It is a GPU feature, so a CPU build refuses it:

```python
try:
    hawk.deploy(g, precision="emulated", targets=("host",))
except hawk.HawkError as refusal:
    print(refusal)
```

```text
the cpu backend refuses 'g': lower: "g": emulated runs on device execution paths; on the host use float64 (target 'host' is not a device)
```

An emulated kernel reads and writes cells. `hawk.emulated_pack` turns float64 values into cells and
`hawk.emulated_unpack` turns them back:

```python
cells = hawk.emulated_pack(np.array([1.0, np.pi]))
print(cells.dtype, hawk.emulated_unpack(cells))
```

```text
uint64 [1.         3.14159265]
```

On a GPU, the whole round trip:

```python
# needs a GPU: an emulated build, run on packed arrays
g_emulated = hawk.deploy(g, precision="emulated", targets=("cuda",))
x = hawk.asarray(hawk.emulated_pack(np.linspace(-1.0, 1.0, 5)), device="gpu")
print(hawk.emulated_unpack(hawk.to_numpy(g_emulated(x, 2.0, 0.5))))
```

The [emulated precision](compiling) section of Compiling states its range and which functions it builds.

## Settings

`settings=` takes one `hawk.build_settings.BuildSettings` value. Every field you leave out keeps the build's default:

| field | what it chooses |
|---|---|
| `emit_form` | how a product, dot, sum or norm is spelled: `"auto"`, `"static"`, `"rolled"` |
| `linalg_form` | how per-sample linear algebra is worked: `"auto"`, `"thread"`, `"team"` |
| `wide_form` | where a per-sample value wider than a thread's registers lives: `"auto"`, `"thread"`, `"team"` |
| `launch_bounds` | `(threads, blocks_per_sm)` for a GPU kernel |
| `fold_rows` | the rows per warp in every kernel that sums over samples |
| `fast_entries` | `True` builds the GPU unit's fast entry points |
| `auto_segmented_set` | `True` also builds the segmented form of every automatic dispatch, for a runner to choose between |

Settings are given to `hawk.build`, which writes the build into a folder; `hawk.load` and `hawk.run` then run it:

```python
from hawk.build_settings import BuildSettings

folder = tempfile.mkdtemp()
hawk.build([g], folder, targets=("host",), settings=BuildSettings(emit_form="rolled"))
out = np.zeros(5)
hawk.run(hawk.load(folder, "g"), x=np.linspace(-1.0, 1.0, 5), a=2.0, b=0.5, out=out)
print(out)
```

```text
[-0.90514825 -0.46211716  0.46211716  0.90514825  0.9866143 ]
```

A value outside a field's choices is refused when the value is made, and a field that no target of the build takes is
refused by the build:

```python
try:
    BuildSettings(emit_form="unrolled")
except hawk.HawkError as refusal:
    print(refusal)
try:
    hawk.build([g], tempfile.mkdtemp(), targets=("host",), settings=BuildSettings(launch_bounds=(128, 2)))
except hawk.HawkError as refusal:
    print(refusal)
```

```text
emit_form must be one of ('auto', 'static', 'rolled'), got 'unrolled'
the cpu backend refuses merge: merge: build settings key "launch_bounds" is declared by none of the targets ["host"]: each target's card names the setting keys it accepts
```

Whether a sum of products runs as a matrix product is not a setting. The backend chooses it, and
`hawk.artifact.describe` states the choice in its `contractions` member (see [Describe a build](howto_describe_a_build)).

## Options

`options=` is a mapping of `"<target id>.<key>"` to a value, given to `hawk.deploy` or `hawk.build`. Each option goes
to the backend of that target, and only to it:

| option | what it chooses |
|---|---|
| `"host.profile"` | the host compile profile: `"native"`, `"portable"`, `"native-vector-math"`, `"native-vector-math-nofma"` (see [Installation](installation)) |
| `"cuda.arch"` | the GPU architecture to build for, such as `"sm_90"` |
| `"cuda.literal_table"` | `True` makes a float64 GPU build read its number literals from one constant table instead of writing each into the instruction |

```python
g_exact = hawk.deploy(g, targets=("host",), options={"host.profile": "native"})
print(g_exact(np.linspace(-1.0, 1.0, 5), 2.0, 0.5))
```

```text
[-0.90514825 -0.46211716  0.46211716  0.90514825  0.9866143 ]
```

A name without its target is refused, and so is a key the backend does not take:

```python
try:
    hawk.deploy(g, targets=("host",), options={"profile": "native"})
except hawk.HawkError as refusal:
    print(refusal)
```

```text
option 'profile' must be spelled '<target id>.<key>'
```

The embedded C target takes its limits as the `profile=` of `hawk.embedded.export`; see [Embedded C target](embedded.md).

## See what a build would use

`hawk.artifact.describe` answers before any build, with no compiler run. Its `precision` and `arg_dtypes` members
show the precision a build would use:

```python
described = hawk.artifact.describe([g], targets=("cuda",), precision="emulated")["g"]
print(described["precision"], described["arg_dtypes"])
```

```text
emulated {'out': 'emulated', 'x': 'emulated', 'a': 'emulated', 'b': 'emulated'}
```

## Where next

- [Describe a build](howto_describe_a_build): everything a backend states about a build.
- [Choose the host compiler](howto_host_compiler): which compiler a backend took.
- [Compiling](compiling): the compile guard, the cache and emulated precision in full.
