# How a kernel is compiled and run

You write a function and call it. This page follows that call, so you can see
where each piece of the program lives. Nothing here is needed to use hawk.

```{code-block} text
@hawk.kernel         k(x, a, b)  first call              later calls
 trace the source →  hawk plan → generate C++/CUDA →     cache hit →  launch
 IR (what it does)   (host or      compile, store in      (no compile)
                      device)      the cache folder
```

## `@hawk.kernel`: your function becomes a description

At decoration hawk reads the **source text** of the function (so it must live in a file or a
notebook cell), rewrites it a little (an `if` on a value becomes a select, a bounded `for` stays a loop) and runs it once on stand-in values. Every operation
it sees is recorded. The result is an intermediate representation: a graph of operations on
named inputs and outputs, with no Python left in it. This is where the refusals come
from (a class instance, an annotation that does not match, a reserved name): they are
raised when you define the kernel, not when you run it.

`return` is how outputs are declared. Each returned value becomes an **output slot**, an array the
call allocates for you. A slot is named after the variable it was returned from, or `out`
(`out0`, `out1`, ... in a tuple) when the value is an expression. The shape of the
`return` (value, tuple, list, dict, nested) is remembered and given back from the call. A
`Mutable` parameter is the other kind of output: an array you pass in, read and written in
place. The derivative kernels of `hawk.diff` are built from the same description, which is
why `return` names show up as gradient keys.

## `k(x, a, b)`: a call reaches the plan

A call hands the arguments to `hawk.deploy`'s plan, which owns launching. The plan looks at where the arrays
live: NumPy arrays mean a host launch on CPU threads, CuPy arrays a device
launch. It builds the kernel for that side on the first call and keeps what it built, so later calls
only launch.

## The build and the cache

For the side chosen, hawk asks the backend library for that side to turn the description into C++ (host) or CUDA (device)
source and to compile it with the host compiler (or the CUDA compiler for the GPU); hawk writes the result with a small manifest. The first build of a kernel logs one line saying where it goes:

```text
building scale in ~/.cache/hawk — delete the directory to rebuild
```

(the line is at INFO level of the `hawk` logger, and a build the cache answers logs nothing; the folder is `$HAWK_CACHE_DIR`, else
`$XDG_CACHE_HOME/hawk`, else `~/.cache/hawk`). The compiled library is stored under a key made from the
generated source, the compile command with its flags, the compiler's identity, the headers the backend library carries, the
optimisation level and the options; a change in any of them is another entry. See [Compiling](compiling) for the rest of the cache. So a second run of your
program, or a second kernel that generates the same code, does not compile again. Delete the
folder to start fresh; it is only a cache.

## Backend, target and device

A **backend** is the compiled library that turns a description into a unit and runs it (`cpu`, `cuda`, `embedded-c`; see
[Installation](installation)). A **target** is what a backend serves, the thing `hawk.build(targets=...)` builds: its exact ids
are `host`, `cuda` and `embedded-c`. A **device** is where a launch runs: the host, or a GPU named `"cuda:0"`. Wherever a
target is named you may also write its class word: `"cpu"` is the served host target and `"gpu"` the served GPU target, so
`hawk.backends.exact_id("gpu")` is `"cuda"` on a machine whose GPU backend is installed. An exact id always wins over a class
word, and a class two served targets share is refused by name. [Run on several devices](howto_several_devices) names the devices.

## Load, plan and record

`hawk.build(kernel, directory)` writes the built unit with its description into a folder, and `hawk.load(directory, name)` opens
it again, so a later process runs it without compiling. `hawk.deploy(kernel)` is the **plan**: it builds on first use, keeps
what it built, and is called to launch. `hawk.deploy(kernel, record=True)`, or a `hawk.Graph(record=True)`, makes a
**record** of the run, which `hawk.reverse` reads to take a gradient ([Derivatives](derivatives)). Nothing in a plan or a record
is needed to write a kernel.

[Every form of a kernel, executed](examples/06_every_form_of_a_kernel) shows each of these
steps from the outside. For how several kernels run as one graph, see `hawk.Graph`.
