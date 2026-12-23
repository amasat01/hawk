# The host compiler

The host target is compiled when you build, by a C++ compiler on your machine. The `cpu` backend finds it, runs it and caches the result; hawk only asks. This page says which compiler it picks, which one a vectorised build wants, and how to see what it decided.

## Which compiler

In order: `$HAWK_CXX` (if set it must resolve: a value that does not is an error, not a reason to try the next), then `$CXX`, then `g++` on `PATH`. With none of them the build is refused with a sentence that names the three. The compiler must accept C++23 (`-std=c++23`).

## Which compiler vectorises

A build asks the backend for a host profile. On x86-64 the default is `native-vector-math` with a GCC compiler and `native` with any other; on arm64 it is `native-vector-math` with any compiler. `native-vector-math` vectorises the sample loop and the math calls in it; `native` compiles for the machine it runs on and keeps results bit-identical to the scalar math library.

Not every GCC vectorises a sample loop that holds a masked branch. Measured: g++ 11.5 does not vectorise the masked sample loop and g++ 14.2 does; a kernel built with the older compiler is correct and runs the samples one at a time. Use a recent g++ (14 or newer) for a host build whose speed matters, and point hawk at it with `HAWK_CXX`:

```
export HAWK_CXX=/usr/bin/g++-14
```

The backend also knows two ranges of GCC releases, 13.0 to 13.3 and 14.0 to 14.2, in which a masked call needs an extra flag. It adds the flag itself for those releases; there is nothing to set.

## What was decided

`hawk.targets.machine("host")` returns what the backend says about the machine and the compiler it found:

```python
from hawk.targets import machine

host = machine("host")
print(host["asked"])                              # the level and the options as the build resolves them
print(host["tools"]["compiler"]["identity"])      # path, version line and digest
print(host["tools"]["compiler"]["family"])        # {'gcc': bool, 'gcc_release': 'major.minor' or None}
```

On a machine whose compiler is Homebrew's clang on arm64 this prints `{'gcc': False, 'gcc_release': None}` for the family and `native-vector-math` as the profile asked.

A change of compiler is a change of the cache key, so the next build compiles again (see [The build cache](howto_build_cache)).
