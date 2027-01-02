# Bring a C++ kernel in, write its derivative back

You have kernels written in C++ against aether's kernel types. hawk can read such a kernel as a hawk kernel, so it builds,
runs and differentiates like one you wrote in Python. It can also write the derivative back as C++ for your own build,
and keep that file current from CMake. This page does all four. It runs on the CPU.

## A C++ kernel

A kernel is an `inline void` function. Each parameter's type gives its role, as in a Python kernel: `PerSample` is one
value per sample, `Uniform` one value shared by all, and `Mutable` the output. This one is a quadratic drag force. Save
it as `drag.h` in your project folder:

```python
import pathlib

pathlib.Path("drag.h").write_text("""\
#pragma once
#include "aether/raise/real.h"

namespace model {

using aether::Mutable;
using aether::PerSample;
using aether::Real;
using aether::Uniform;

inline void drag(PerSample<Real> v, Uniform<Real> cd, Mutable<Real> force) {
    force = -cd * v * aether::math::abs(v);
}

} // namespace model
""")
```

## Read it as a hawk kernel

`hawk.raise_kernel` takes your build (the `entry` file, the `roots` of your project, the `include` folders) and the
kernel's qualified C++ name. The backend reads the C++ with the headers it holds, and you get a hawk kernel back:

```python
import numpy as np

import hawk

drag = hawk.raise_kernel({"entry": "drag.h", "roots": ["."], "include": ["."]}, "model::drag")
v = np.array([-2.0, -1.0, 0.5, 3.0])
print(drag)
print(drag(v=v, cd=0.1))
```

```text
<Kernel model_drag slots=3>
[ 0.4    0.1   -0.025 -0.9  ]
```

It differentiates like any kernel. The gradient of the force with respect to `v` is `-2 cd |v|`:

```python
drag_vjp = hawk.Kernel("drag_vjp", hawk.diff.vjp(drag, wrt=("v",)))
print(drag_vjp(v=v, cd=0.1, bar_force=np.ones(4), bar_v=np.zeros(4)))
```

```text
[-0.4 -0.2 -0.1 -0.6]
```

## Write its derivative as C++

`hawk.write_derivative` reads the kernel and returns its derivative as C++ text, ready to include in your build. The
`direction` is `"forward"` or `"reverse"`. The first line records what the text was derived from:

```python
text = hawk.write_derivative(pathlib.Path("drag.h"), "model::drag", wrt=("v",), direction="reverse")
print(text)
```

```text
// derived by hawk: kernel=model::drag direction=reverse wrt=v primal=5e19de9656782316f698092ec02c3db858e4ff7564f9e25db6bad69892f10e70 name=model_drag_vjp
#include "aether/macros.h"
#include "aether/math/math.h"
#include "aether/raise/real.h"

AETHER_DEVICEHOST() inline void model_drag_vjp(
    aether::PerSample<aether::Real> bar_force, aether::Uniform<aether::Real> cd,
    aether::PerSample<aether::Real> v, aether::Mutable<aether::Real> bar_v)
{
    aether::Real value0 = -cd;
    bar_v = ((bar_force * (value0 * v)) * (v >= 0.0 ? aether::Real(1.0) : aether::Real(-1.0))) + ((bar_force * aether::math::abs(v)) * value0);
}
```

`hawk.derivative_is_current` reads the kernel again and says whether the text still matches it. An edit that changes
no computation, such as a comment, leaves it current:

```python
print(hawk.derivative_is_current(text, pathlib.Path("drag.h")))
```

```text
True
```

## From the command line

`python -m hawk derive` does the same from a shell: the source, the kernel, then `--wrt` and `--direction`. `-o`
writes the file, and only rewrites it when its bytes change:

```console
$ python -m hawk derive drag.h model::drag --wrt v --direction reverse -o drag_vjp.h
```

`--check` takes the derivative file, then the source. It exits 0 when the file is current, and 1 with the command
that regenerates it when the kernel has changed:

```console
$ python -m hawk derive --check drag_vjp.h drag.h
$ echo $?
0
```

After `force = -cd * v * ...` is changed to `force = -2.0 * cd * v * ...` in `drag.h`:

```console
$ python -m hawk derive --check drag_vjp.h drag.h
The derivative of model::drag in drag_vjp.h is stale; regenerate it with: python -m hawk derive drag.h model::drag --wrt v --direction reverse --name model_drag_vjp -o drag_vjp.h
$ echo $?
1
```

Every option and exit status is on the [command line](reference/command-line) page.

## Keep it current in CMake

`python -m hawk cmake-dir` prints the folder of `HawkDerive.cmake`. Its `hawk_derive` function writes the derivative
into your build folder before your target compiles, adds that folder to the target's include path, and writes it again
whenever the source, or a header of your project it includes, changes. It needs CMake 3.20 or newer:

```cmake
cmake_minimum_required(VERSION 3.20)
project(drag_app CXX)

execute_process(COMMAND python3 -m hawk cmake-dir OUTPUT_VARIABLE HAWK_CMAKE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
include("${HAWK_CMAKE_DIR}/HawkDerive.cmake")

add_executable(app main.cpp)
target_compile_features(app PRIVATE cxx_std_20)
target_include_directories(app PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${AETHER_INCLUDE_DIR}")
hawk_derive(TARGET app SOURCE drag.h KERNEL model::drag WRT v DIRECTION reverse)
```

`AETHER_INCLUDE_DIR` stands for the folders your target already compiles aether's headers from. From a source
checkout of aether that is two folders, because its headers include `raptor_integers.h`: aether's own and the one
holding that file. The written file is
named after the function, `model_drag_vjp.h`, so `main.cpp` includes it by that name:

```cpp
#include "drag.h"
#include "model_drag_vjp.h"

int main() { return 0; }
```

```console
$ cmake -S . -B build -DAETHER_INCLUDE_DIR="<the folders of aether's headers>"
$ cmake --build build
[ 33%] Writing the derivative of model::drag for app
[ 66%] Building CXX object CMakeFiles/app.dir/main.cpp.o
[100%] Linking CXX executable app
[100%] Built target app
```

`hawk_derive` also takes `NAME` (the function's name), `OUT` (the file) and `PYTHON` (the interpreter that has hawk,
`python3` by default).

## Where next

- [Derivatives](derivatives): forward and reverse, and what is exact.
- [Gradients, backward](tutorials/04_gradients_backward): running a reverse derivative in full.
- [Command line](reference/command-line): `derive` and `cmake-dir`, every option.
