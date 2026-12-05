# Contributing

The manifesto behind [How we build](https://amasat01.github.io/raptor/content/principles.html):

<!-- manifesto:begin -->
Bloat is future technical debt.<br>
Excessive abstraction hides reality.<br>
Focus and clear boundaries promote flexibility and seamless integration.<br>
Efficiency safeguards portability and scale.<br>
Performance unlocks capabilities.<br>
Rigor earns trust.<br>
Simplicity enables discovery.
<!-- manifesto:end -->

Read [How we build](https://amasat01.github.io/raptor/content/principles.html) first: the twelve rules every pull request in the
family is read against, plus the style, release and license terms.

**This repo:** turns your Python into fast kernels. It traces a function, emits C++ built on aether, compiles it, and differentiates it.
Running a device artifact is eagle's job.

## Build and run the gate

hawk has a compiled half (`hawk._core`) and builds against two sibling checkouts. Clone `aether`, `eagle` and `hawk` side by side. The compiled AERIE libraries come as three wheels (`raptor-aerie`, `raptor-aerie-cpu`, `raptor-aerie-cuda`), built by the library repository's `ci/wheels.py build`; install them first, then:

```bash
pip install <wheels>/*.whl              # the AERIE wheels, first
pip install -e .[test]                  # builds hawk._core; $HAWK_AETHER_INCLUDE / $HAWK_EAGLE_INCLUDE override the sibling paths
python -m pytest tests -q -m "not gpu"  # the gate (.github/workflows/ci.yml)
python -m pytest tests -q -m "not gpu" --host-only  # the same on a machine with no device toolchain: see below
```

The three rows that load a deliberately wrong library need `AERIE_FIXTURES`, the library repository's `binding/build` folder; without it they are skipped, and `make gate-test` refuses to start.

Most tests also need `eagle` installed as a Python package to run traced kernels. Without it, host artifacts still run through
`hawk.load` and `hawk.run`. The free-threading rows run with `python -m pytest tests -m ft -W error::RuntimeWarning`.

`--host-only` (an option of `tests/conftest.py`) builds only the host targets of every fixture and test that also builds for a device, so a machine without a device toolchain runs their host rows instead of reporting the whole row `toolchain-absent`. A row that needs a device array or a device build is skipped with the reason `--host-only: this row needs a device`. Without the option, every build is what the test asks.

The embedded-C rows (`tests/test_embedded_*.py`) compile the emitted C and run cppcheck's MISRA addon over it, so they need a C
compiler and cppcheck (`brew install cppcheck`, or `apt-get install cppcheck`). Without them the rows fail rather than skip: a
skipped check certifies nothing. `$HAWK_CC` names the C compiler and `$HAWK_CPPCHECK` the cppcheck binary when they are not on
`PATH`.

The framework bridges (`hawk.frameworks.jax`, `.warp`, `.torch`) have their own legs, run under an interpreter that holds the frameworks: `make gate-bridges BRIDGE_PYTHON=<python>` for the rows without a card and `make gate-bridges-gpu` for those with one, beside the variables of the other legs. `BRIDGES` (default `jax warp torch`) names the frameworks asked and `BRIDGE_PATH` extra module directories. A framework that does not import stops the leg, and its last line says which bridges ran.

Docs (`cd docs`): `pip install -r requirements.txt` (it pulls the shared `raptor-docs` package; offline, `pip install ./site` from a
checkout of the landing site). `make strict` (zero warnings), `make linkcheck`, and for notebooks `make nbexec` then `make nbcheck`.
Keep a new notebook under a minute with small committed outputs. `make nbcheck-hosted` runs them as a Colab user would; the comments
above the target in `docs/Makefile` say what it needs. Settings for these tools are in `docs/raptor_docs.toml`;
`python -m raptor_docs.fresh --check` tells whether the generated numbers and the capability map are current (`--write` regenerates).

## What a PR here must show

- **Generated code mirrors the user's Python.** The emitted C++ keeps the user's names and structure, so it reads beside their
  source. A change to emit shows the generated code before and after for a small kernel.
- **A new native function touches six files in two repos.** Follow
  [Add a native function](https://amasat01.github.io/hawk/content/contributing/add_a_native_function.html); the gate
  (`tests/test_math_namespace.py`) fails if a step is missed.
- **Limits.** What hawk cannot spell is stated once, with the way out, in
  [when hawk can't spell it](https://amasat01.github.io/hawk/content/vocabulary/when_hawk_cant_spell_it.html).
- **Derivatives and host/device.** A new op has a derivative rule and runs on host and device.
- The family checklist from [How we build](https://amasat01.github.io/raptor/content/principles.html), nothing more.

## Style specifics

`ruff` as configured in `pyproject.toml` (line length 88, pep257 docstrings). Run `ruff check .` before pushing.

## Release

Every pull request to main carries one label: `release:patch`, `release:minor`, `release:major`, `release:rc`, or `release:none` for a docs-only change. The version is the latest `vX.Y.Z` git tag plus that label; nothing in the tree holds it. The pull request body is the release note. The whole flow is in [RELEASING.md](https://github.com/amasat01/raptor/blob/main/RELEASING.md).
