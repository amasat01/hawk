#!/usr/bin/env bash
# tsan-ft gate: the binding and the cpu backend library of the backends repository, and hawk._core with hawk's host kernels, all built
# with ThreadSanitizer; the free-threading (`ft`) rows run under a TSan free-threaded CPython (build_tsan_python.sh), reaching the
# compiled code the way every hawk install does: through the binding wheel and the entry points of the backend wheels.
#
#   tests/sanitize/tsan_ft.sh <tsan-python>        (run from the hawk root)
#
# Inputs from the environment: HAWK_AETHER_INCLUDE and HAWK_EAGLE_INCLUDE (the aether and eagle checkouts, as for any hawk build),
# AERIE_DIR (the backends repository checkout; its siblings aether and raptor must stand beside it, as for any build of the
# repository, and aether is the checkout HAWK_AETHER_INCLUDE names), CC/CXX (default clang/clang++; the TSan runtime must
# match the interpreter's). No GPU is used. The repository builds its binding and library through its gate with
# AERIE_SANITIZE=thread (ci/gate.sh states what that covers: the C and C++ objects, not the Rust code).
#
# GREEN needs all of:
#   (i)   the interpreter is TSan-built with the GIL off, and the binding, the cpu library and _core carry TSan
#         instrumentation;
#   (ii)  the canary race IS reported without hawk's suppressions (the detector is live and reaches _core);
#   (iii) the binding's own tests and the ft rows collect, pass, and produce ZERO TSan reports with CPython's suppressions
#         + tests/sanitize/tsan.supp. The host kernels hawk compiles at run time are instrumented too ($HAWK_CXX wraps
#         $CXX with -fsanitize=thread).
set -euo pipefail

py="${1:?usage: tests/sanitize/tsan_ft.sh <tsan-python>}"
root="$(pwd)"
[ -f "$root/pyproject.toml" ] && [ -d "$root/hawk" ] || { echo "run from the hawk root"; exit 2; }
: "${HAWK_AETHER_INCLUDE:?set HAWK_AETHER_INCLUDE to an aether checkout}"
: "${HAWK_EAGLE_INCLUDE:?set HAWK_EAGLE_INCLUDE to an eagle checkout}"
: "${AERIE_DIR:?set AERIE_DIR to the backends repository checkout}"
aerie="$(cd "$AERIE_DIR" && pwd)"
for sibling in aether raptor; do
    [ -d "$aerie/../$sibling" ] || { echo "the backends repository needs its sibling $sibling beside it ($aerie/../$sibling)"; exit 2; }
done
work="$root/build/tsan"
prefix="$(cd "$(dirname "$py")/.." && pwd)"
cpython_supp="$prefix/share/tsan/suppressions_free_threading.txt"
[ -f "$cpython_supp" ] || { echo "RED: no CPython TSan suppressions at $cpython_supp"; exit 1; }
mkdir -p "$work"
cat "$cpython_supp" "$root/tests/sanitize/tsan.supp" > "$work/all.supp"
export CC="${CC:-clang}" CXX="${CXX:-clang++}" CUDA_VISIBLE_DEVICES=""

# (i) the interpreter
"$py" -c "
import sys, sysconfig
assert '--with-thread-sanitizer' in (sysconfig.get_config_var('CONFIG_ARGS') or ''), 'not a TSan build'
assert sys._is_gil_enabled() is False, 'GIL is enabled'
print('TSan CPython', sys.version.split()[0], 'GIL off')"

rm -rf "$work/venv"
"$py" -m venv --without-pip "$work/venv"
venv_py="$work/venv/bin/python"
# pip into the venv (the interpreter is built without ensurepip)
curl -fsSL -o "$work/get-pip.py" https://bootstrap.pypa.io/get-pip.py
"$venv_py" "$work/get-pip.py" --quiet
"$venv_py" -m pip install --quiet --only-binary=:all: pytest numpy scipy \
    "scikit-build-core>=0.10" "setuptools-scm>=8" "nanobind>=3.1,<4"

# the binding and the libraries, built by the repository's own gate with the sanitizer option: its binding leg builds the module
# for this interpreter, the libraries, and runs the binding's tests (their reports go to the same folder as the ft rows')
rm -rf "$work/reports" && mkdir -p "$work/reports"
# binding/build.sh names its compiler `clang` and the gate reads the contract libraries with LLVM's nm: the interpreter's compiler
# and the newest llvm-nm go first on the path
mkdir -p "$work/bin"
ln -sf "$(command -v "$CC")" "$work/bin/clang"
nm_tool="$(command -v llvm-nm || ls /usr/lib/llvm-*/bin/llvm-nm | tail -n 1)"
cd "$aerie"
rm -rf dist/wheels
# The cuda library of the repository is not under test here (no device, and its objects are not instrumented): the gate runs on a
# machine without a device toolkit, as the repository's own CI does, so the library is built without the device runtime (the rule
# in backends/cuda/build.rs) and its tests expect the absent-tool answer. nvcc, which the ft rows use later for their compile-only
# bundles, is not asked to build the door with this job's TSan compiler as its host compiler.
gate_path=""
IFS=: read -r -a path_dirs <<< "$work/bin:$PATH"
for dir in "${path_dirs[@]}"; do
    [ -x "$dir/nvcc" ] || gate_path="${gate_path:+$gate_path:}$dir"
done
set +e
env -u HAWK_NVCC PATH="$gate_path" NM="$nm_tool" PYTHON="$venv_py" AERIE_SANITIZE=thread \
    AERIE_AETHER_SRC="$HAWK_AETHER_INCLUDE" AERIE_EAGLE_SRC="$HAWK_EAGLE_INCLUDE" \
    TSAN_OPTIONS="suppressions=$work/all.supp second_deadlock_stack=1 log_path=$work/reports/binding" \
    sh ci/gate.sh binding
rc=$?
set -e
if [ "$rc" -ne 0 ]; then
    cat "$work"/reports/binding.* 2>/dev/null || true
    echo "RED: the sanitizer build of the binding and the libraries, or the binding's tests under it (gate rc=$rc)"; exit 1
fi
# the wheels, written by the interpreter they are for, and installed by name from their folder like every other hawk environment
"$venv_py" ci/wheels.py build
"$venv_py" -m pip install --quiet --no-index --no-deps dist/wheels/*.whl
cd "$root"

# hawk._core, instrumented, with debug info so reports name file:line; then the siblings given are what the environment ends with
CFLAGS="-fsanitize=thread -g -O2" CXXFLAGS="-fsanitize=thread -g -O2" LDFLAGS="-fsanitize=thread" \
    "$venv_py" -m pip install --quiet --no-deps --no-build-isolation \
    -Ccmake.build-type=RelWithDebInfo -Cinstall.strip=false -Cbuild-dir="build/tsan-{wheel_tag}" -e "$root"
"$venv_py" tools/check_siblings.py --wheels "$aerie/dist/wheels"
for target in "$("$venv_py" -c 'import hawk._core as m; print(m.__file__)')" \
              "$("$venv_py" -c 'import _aerie as m; print(m.__file__)')" \
              "$(find "$work/venv" -name 'libaerie_cpu.*' | head -n 1)"; do
    [ -n "$target" ] || { echo "RED: an instrumented file is missing from the environment"; exit 1; }
    n_tsan="$({ nm -D "$target" 2>/dev/null || nm "$target"; } | grep -c __tsan_ || true)"
    [ "$n_tsan" -gt 0 ] || { echo "RED: $target carries no TSan instrumentation"; exit 1; }
    echo "instrumented: ${target##*/} ($n_tsan __tsan_ symbols)"
done

# run-time host kernels: the same compiler, instrumented, in a private cache
printf '#!/bin/sh\nexec %s -fsanitize=thread -g "$@"\n' "$(command -v "$CXX")" > "$work/bin/tsan-cxx"
chmod +x "$work/bin/tsan-cxx"
export HAWK_CXX="$work/bin/tsan-cxx" HAWK_CACHE_DIR="$work/kernel-cache"
rm -rf "$HAWK_CACHE_DIR"

# (ii) non-vacuity: the canary race must be reported with only CPython's file
TSAN_OPTIONS="suppressions=$cpython_supp exitcode=0 log_path=$work/reports/canary" \
    "$venv_py" - <<'EOF'
import threading
import hawk._core as core
threads = [threading.Thread(target=lambda: [core._unsynchronised_bump() for _ in range(20000)])
           for _ in range(8)]
for t in threads: t.start()
for t in threads: t.join()
EOF
if ! cat "$work"/reports/canary.* 2>/dev/null | grep -q "unsynchronised_bump"; then
    echo "RED: the canary race was not reported — TSan is not reaching _core"; exit 1
fi
echo "canary race reported (detector live)"

# (iii) the ft rows, with every suppression
n_ft="$(cd "$root" && "$venv_py" -m pytest tests -m ft --collect-only -q -p no:cacheprovider | grep -c '::' || true)"
[ "$n_ft" -gt 0 ] || { echo "RED: no ft rows collected"; exit 1; }
set +e
(cd "$root" && TSAN_OPTIONS="suppressions=$work/all.supp second_deadlock_stack=1 log_path=$work/reports/ft" \
    "$venv_py" -m pytest tests -m ft -q -rs -p no:cacheprovider --basetemp="$work/pytest")
rc=$?
set -e
n_reports="$(cat "$work"/reports/ft.* 2>/dev/null | grep -c 'WARNING: ThreadSanitizer' || true)"
# a TSan-fatal child (compiler trampoline, subprocess) must never read as success:
# the default exitcode (66) is kept for the ft run, and fatal lines are surfaced
if cat "$work"/reports/ft.* 2>/dev/null | grep -q -E 'FATAL: ThreadSanitizer|ERROR: ThreadSanitizer'; then
    echo "RED: ThreadSanitizer fatal error in a process of the ft run:"
    cat "$work"/reports/ft.* | grep -E -A12 'FATAL: ThreadSanitizer|ERROR: ThreadSanitizer' | head -60; exit 1
fi
if [ "$n_reports" -gt 0 ]; then
    echo "RED: $n_reports TSan report(s):"; cat "$work"/reports/ft.*; exit 1
fi
[ "$rc" -eq 0 ] || { echo "RED: ft rows failed (pytest rc=$rc)"; exit 1; }
echo "GREEN: ft rows under TSan ($n_ft collected), 0 reports"
