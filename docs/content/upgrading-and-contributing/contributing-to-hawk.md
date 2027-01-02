# Contributing to hawk

hawk turns your Python into fast kernels. It traces a function, writes C++ for it, and differentiates it. The compiled backend libraries compile and run the result. hawk itself is pure Python.

This page shows how to get a working checkout, how to run the gate that every change has to pass, and what a pull request must show. Read [How we build](https://amasat01.github.io/raptor/content/principles.html) first: it holds the rules every pull request in the family is read against.

## Set up

Clone `aether`, `eagle` and `hawk` side by side. Some tests read the headers of a sibling checkout.

The compiled backends come as four wheels: `raptor-backend`, `raptor-backend-cpu`, `raptor-backend-cuda` and `raptor-backend-embedded-c`. The backends repository builds them with `ci/wheels.py build`. Install them first, then hawk:

```bash
pip install <wheels>/*.whl
pip install -e .[test]
```

`HAWK_AETHER_INCLUDE` and `HAWK_EAGLE_INCLUDE` name the sibling checkouts for the tests that read them. hawk needs Python 3.12 or newer.

## Run the tests

```bash
python -m pytest tests -q -m "not gpu"
```

This is the test run of the gate. A few points about it:

- **No device toolchain?** Add `--host-only`. Every test that also builds for a device then builds only for the host, and a test that needs a device array or a device build is skipped with a reason that says so. Without the option, every build is what the test asks for.
- **Three tests load a deliberately wrong library.** They need `AERIE_FIXTURES`, the `binding/build` folder of the backends repository. Without it they are skipped, and `make gate-test` refuses to start.
- **Free-threading tests** run with `python -m pytest tests -m ft -W error::RuntimeWarning`.
- **Embedded-C tests** (`tests/test_embedded_*.py`) compile the emitted C and run cppcheck's MISRA addon over it. They need a C compiler and cppcheck. Without them the tests fail instead of skipping, because a skipped check certifies nothing. `HAWK_CC` names the C compiler and `HAWK_CPPCHECK` the cppcheck binary when they are not on `PATH`.
- **Framework bridges** (`hawk.frameworks.jax`, `.warp`, `.torch`) have their own legs, run under an interpreter that holds the frameworks. See `gate-bridges` below.

## The gate

`make` runs the same legs as CI, so what passes here passes there. The legs build a fresh virtual environment under `build/gate`, except `gate-lint`, which has its own. Set `GATE_REUSE=1` to keep it while you work, and give a single file to `PYTEST_ARGS`:

```bash
GATE_REUSE=1 make gate-test PYTEST_ARGS="tests/test_foo.py"
```

| Target | What it checks |
| --- | --- |
| `make gate` | The legs that need no card: `gate-lint`, `gate-test`, `gate-names` and `gate-docs`. |
| `make gate-lint` | `ruff check`, the manifesto copy in `CONTRIBUTING.md`, and that the documented numbers and the capability map match the committed cards. |
| `make gate-test` | The tests that are not marked `gpu`. |
| `make gate-names` | Every public name has a test that mentions it. The names without one are in `ci/public_names_untested.txt`, which may only shrink. |
| `make gate-docs` | Every notebook runs on the CPU, the Sphinx build has no warnings, and every public name has a page. |
| `make gate-gpu` | The tests marked `gpu`, then the wide-value checks. This needs a card. |
| `make gate-all` | `make gate` and `make gate-gpu`. |
| `make gate-bridges`, `make gate-bridges-gpu` | The framework bridge tests that are not marked `gpu`, and those that are. `BRIDGE_PYTHON` names the interpreter, `BRIDGES` the frameworks (default `jax warp torch`). A framework that does not import stops the leg. |

The legs read their inputs from variables. A missing one stops the gate before it starts, with a message that names it.

| Variable | What it names |
| --- | --- |
| `AERIE_WHEELS` | The folder with the four backend wheels. |
| `AERIE_FIXTURES` | The folder with the loader's fixture libraries (`gate-test`). |
| `AETHER_SRC`, `EAGLE_SRC`, `RAPTOR_SRC` | Checkouts of the sibling repositories whose files some tests and generators read. |
| `SITE_SRC` | A checkout of the landing site: the documentation skin and the freshness generator (`gate-lint`, `gate-docs`). |
| `CXX` | The C++ compiler. |
| `CUDACXX`, or `nvcc` on `PATH` | The device compiler. |
| `HAWK_CPPCHECK`, or `cppcheck` on `PATH` | The cppcheck binary. |

`GATE_JOBS` (default 2) is the build parallelism. `PYTEST_JOBS` is the number of test workers, one test file each, and defaults to `GATE_JOBS`.

## Style

`ruff` is the linter, configured in `pyproject.toml`. Run `ruff check` before you push. The gate runs it too.

## Documentation

From the `docs` folder:

```bash
pip install -r requirements.txt
make strict      # the build, with every warning an error
make linkcheck
make nbexec      # run the notebooks, then
make nbcheck     # check them
```

Keep a new notebook under a minute, with small committed outputs. `make nbcheck-hosted` runs notebooks the way a Colab user would. The comments above that target in `docs/Makefile` say what it needs. The settings of these tools are in `docs/raptor_docs.toml`. `python -m raptor_docs.fresh --check` says whether the generated numbers and the capability map are current, and `--write` regenerates them.

The pages of the reference section are written by the scripts in `docs/generate`. Run a script to rewrite its page, and run it with `--check` to see whether the committed page is current. Do not edit those pages by hand.

## What a pull request must show

- **Generated code mirrors your Python.** The C++ hawk emits keeps your names and structure, so it reads beside your source. A change to what is emitted shows the generated code before and after, for a small kernel.
- **A new function in `hawk.math` has a test row.** `tests/test_math_namespace.py` lists every name in `hawk.math.__all__`, runs each one, and fails when a name has no row.
- **A new operation has a derivative rule, and runs on the host and on a device.**
- **A limit is stated once, with the way out.** If hawk cannot spell something, say so where the documentation lists what hawk cannot spell, and not again elsewhere.
- The checklist from [How we build](https://amasat01.github.io/raptor/content/principles.html), and nothing more.

## Release

The version of a release is the top heading of `CHANGELOG.md`, in the form `## X.Y.Z (date)`. A change that is not released yet sits under `## Unreleased`.

A pull request to `main` carries one label that agrees with that heading: `release:patch`, `release:minor`, `release:major`, `release:rc`, or an exact `release:X.Y.Z`. A docs-only change carries `release:none` and tags nothing. After the merge, the tag `vX.Y.Z` is put on the merged commit and publishing starts. If the label and the heading disagree, nothing is published.

The pull request body is the release note.
