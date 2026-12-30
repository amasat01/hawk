% Written by docs/generate/gen_command_line.py; do not edit by hand.

# Command line

hawk has a small command line, `python -m hawk`. For a project that writes C++, `derive` writes the
derivative of a C++ kernel and `cmake-dir` tells CMake where hawk's CMake function is. For any project, `guide` prints the
usage guide and `add-guide` adds it to the project.

The exit status is: 0 on success (or a current derivative), 1 when the library refuses a kernel, a derivative is stale, the guide is absent from the install or ``add-guide`` refuses to touch a file it did not write or one edited since, 2 on a usage error or when ``add-guide`` has no terminal to ask and no ``--yes``.

## `add-guide`

Add the usage guide to the project in the current folder: .agents/skills/hawk/ and a marked section of AGENTS.md; prints what it will write and asks first.

```
python -m hawk add-guide [options]
```

| Option | Takes | What it does |
| --- | --- | --- |
| `--yes` | nothing | Write without asking; needed when no terminal is there to ask. |
| `--remove` | nothing | Remove what add-guide wrote; refuses when a file was edited since. |

## `cmake-dir`

Print the folder holding HawkDerive.cmake.

```
python -m hawk cmake-dir
```

## `derive`

Write the derivative of a kernel as C++, or check that a written one is current.

```
python -m hawk derive ITEM... [options]
```

`ITEM` is source... kernel; with --check: derivative file, then source...; a source is a file or file:first-last.

An argument that starts with `@` names a file whose lines are read as one argument each, which is how a build passes a long list.

| Option | Takes | What it does |
| --- | --- | --- |
| `--wrt` | a value | Comma-separated names of the inputs to differentiate. |
| `--direction` | `forward` or `reverse` | Which derivative to write. Default: `forward`. |
| `--name` | a value | Name of the written function. |
| `-I` | `DIR` | A folder to search for headers, as for the compiler. Can be given more than once. |
| `-D` | `N[=V]` | A macro to define, as for the compiler. Can be given more than once. |
| `--std` | a value | Language standard of the build. |
| `-o` | a value | Write the text to this file, only if its bytes differ. |
| `--depfile` | a value | With -o, write a make dependency file for the output: the source files and headers the raise read. |
| `--check` | nothing | Exit 0 if the derivative file is current, 1 with the command that regenerates it if not. |

## `guide`

Print the usage guide, after one line naming where the guide and the reference index are installed.

```
python -m hawk guide
```

## From CMake

`python -m hawk cmake-dir` prints the folder, so a project can ask hawk for it and include the file:

```cmake
execute_process(COMMAND python3 -m hawk cmake-dir OUTPUT_VARIABLE HAWK_CMAKE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
include("${HAWK_CMAKE_DIR}/HawkDerive.cmake")
```

hawk_derive: write the derivative of a C++ kernel into the build tree.

```cmake
hawk_derive(TARGET <target> SOURCE <file> KERNEL <qualified name> WRT <a;b>
            [DIRECTION forward|reverse] [NAME <function>] [OUT <file>] [PYTHON <interpreter>])
```

Runs `python -m hawk derive` before \<target> compiles and writes OUT (default \${CMAKE_CURRENT_BINARY_DIR}/\<name>.h, \<name> being NAME or \<kernel>_jvp / \<kernel>_vjp with `::` written `_`), then adds OUT's folder to \<target>'s include path, so the target includes the file by its name. The include directories and compile definitions are those of \<target>; they reach the command in a response file written when CMake generates the build system.

The derivative is regenerated when SOURCE or any project header it includes changes: the library names the files it read, and the command writes them as a dependency file (DEPFILE) beside OUT. OUT is rewritten only if its bytes differ, so an edit that changes no computation (a comment, the layout) does not rebuild what includes it. The files watched are those read from SOURCE's folder and from the include directories of \<target>. CMake 3.20 or newer: the first version in which DEPFILE is honoured by the Makefile generators.
