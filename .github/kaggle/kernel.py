# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
#
# The script Kaggle runs on a T4: it installs hawk the way a user does, checks that JAX sees the GPU, then either
#   --mode tests      runs the rows hawk marks `gpu` (the marker the card-bound rows carry) and the wide-value placement checks
#                     against the installed wheels, from a copy of the suite outside the checkout, or
#   --mode notebooks  runs EVERY docs notebook (site and hawk; found by glob, see raptor_docs.nb.discover), each from a copy
#                     in an empty directory with its setup cell executing for real (the Kaggle branch), and records
#                     PASS / FAIL / SKIP + seconds per notebook,
# and writes result.json. drive.py pushes it with the settings below filled in, one kernel per mode and CUDA leg; `--local`
# runs the same steps in the current environment (no install, no Kaggle paths).
#
# Where the packages come from (--source):
#   pypi         `pip install "raptor-hawk[cudaNN]"` at an optional version: what a user types, and the release-time proof.
#   prerelease   a proof before anything is on PyPI. The backend wheels are the assets of a GitHub pre-release of the backends
#                repository (public: nothing is uploaded here and no token reaches this machine); hawk is built from a checkout
#                of --hawk-ref, against the aether and eagle checkouts the backends repository's .github/companions pins.
# The kernel only installs from PyPI or fetches public things (a repository at a ref, a release asset): the workflow uploads no
# repository source.
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

# drive.py replaces the next line with the run settings.
EMBEDDED_CONFIG = None

ORG = "https://github.com/amasat01"
#: the account the repositories belong to, as the last part of ORG
OWNER = ORG.rsplit("/", 1)[1]
SITE_REPO = "amasat01.github.io"
BACKENDS_REPO = "aerie"
FAMILY = ("raptor-hawk", "raptor-backend", "raptor-backend-cpu", "raptor-backend-cuda", "jax", "jaxlib", "cupy-cuda12x",
          "cupy-cuda13x", "torch")
# Kaggle's machines are x86-64 Linux: the backend wheels of that platform are the ones to fetch.
WHEEL_PLATFORM = ("manylinux", "x86_64")


def gpu_slots():
    """The GPUs this run may use: the ``CUDA_VISIBLE_DEVICES`` it was given, else every GPU ``nvidia-smi -L`` lists."""
    given = os.environ.get("CUDA_VISIBLE_DEVICES")
    if given is not None:
        return [g for g in given.split(",") if g.strip()]
    r = sh("nvidia-smi", "-L", capture=True)
    return [str(i) for i, ln in enumerate(r.stdout.splitlines()) if ln.startswith("GPU ")] if r.returncode == 0 else []


def slot_env(gpu, slots):
    """One worker's share: its own GPU and an equal share of the CPU cores."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return {"CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": str(max(1, cores // max(1, len(slots))))}


def header(text):
    print("\n" + "=" * 72 + "\n== " + text + "\n" + "=" * 72, flush=True)


def sh(*cmd, cwd=None, env=None, capture=False):
    cmd = [str(c) for c in cmd]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=capture)
    return r if capture else r.returncode


def settings():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="tests", choices=("tests", "notebooks"), help="the gpu-marked rows, or every docs notebook")
    ap.add_argument("--nb-timeout", type=int, default=900, help="notebooks mode: seconds one notebook may run before it FAILs")
    ap.add_argument("--only", default="", help="notebooks mode: run only notebooks whose path contains this text")
    ap.add_argument("--local", action="store_true", help="use the current environment; no install, no Kaggle paths")
    ap.add_argument("--cuda", default="12", help="CUDA major of the extra: 12 or 13")
    ap.add_argument("--source", default="pypi", choices=("pypi", "prerelease"))
    ap.add_argument("--version", default="", help="source pypi: the exact raptor-hawk version (default: the newest)")
    ap.add_argument("--hawk-ref", default="main", help="hawk branch or tag: the tests and notebooks, and the build when source is prerelease")
    ap.add_argument("--aerie-ref", default="", help="source prerelease: tag of the backends pre-release (default: the newest one)")
    ap.add_argument("--site-ref", default="main", help="branch or tag of the landing-site repository (its docs tooling and notebooks)")
    ap.add_argument("--hawk-src", help="local hawk checkout (--local)")
    ap.add_argument("--site-src", help="local checkout of the site repository (--local, notebooks mode)")
    ap.add_argument("--out", help="directory for result.json (default: /kaggle/working, or ./out with --local)")
    args = ap.parse_args()
    cfg = dict(vars(args))
    if EMBEDDED_CONFIG and not args.local:
        cfg.update(EMBEDDED_CONFIG)
    return argparse.Namespace(**cfg)


def driver_info():
    r = sh("nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader", capture=True)
    if r.returncode != 0 or not r.stdout.strip():
        return None, None
    drv, name = [s.strip() for s in r.stdout.splitlines()[0].split(",", 1)]
    return drv, name


def make_env_python(cfg, work):
    """The interpreter the run uses. CUDA 12 runs in the image's own Python, as a Kaggle user does (the image is
    CUDA 12). CUDA 13 gets a clean venv: on top of the image's CUDA 12 packages it would mix two CUDA releases.
    Python older than 3.12 also gets a venv (hawk needs 3.12)."""
    clean = not cfg.local and cfg.cuda == "13"
    if cfg.local or (sys.version_info >= (3, 12) and not clean):
        return sys.executable, False
    sh(sys.executable, "-m", "pip", "install", "-q", "uv")
    want = sys.executable if sys.version_info >= (3, 12) else "3.12"
    venv = work / "venv"
    if sh(sys.executable, "-m", "uv", "venv", "--seed", "--python", want, venv) != 0:  # --seed: pip, which the notebooks' setup cell calls
        raise SystemExit("could not create a clean Python environment with uv")
    return str(venv / "bin" / "python"), True


def pip(py, use_uv, *args):
    # uv takes a package from the first index that has it; best-match keeps PyPI's versions beside the torch index
    cmd = ([sys.executable, "-m", "uv", "pip", "install", "--python", py, "--index-strategy", "unsafe-best-match"]
           if use_uv else [py, "-m", "pip", "install"])
    rc = sh(*cmd, *args)
    # pip hides the compiler's output on a failed build; run it once more verbose so the log shows the error
    return sh(*cmd, "-v", *args) if rc else rc


def torch_index(cfg):
    """PyPI's torch wheels bundle CUDA 12; the CUDA 13 run takes torch built for CUDA 13."""
    return ["--extra-index-url", "https://download.pytorch.org/whl/cu130"] if cfg.cuda == "13" else []


CUDA13_FINDER = """
import importlib.metadata as md, json, re
out = []
for d in md.distributions():
    name, ver = d.metadata["Name"] or "", d.version or ""
    low = name.lower().replace("_", "-")
    stack = (re.fullmatch(r"nvidia-.*-cu13", low) or "cuda13" in low or low.startswith("jax-cuda13")
             or (low in ("torch", "torchvision", "torchaudio") and "+cu13" in ver)
             or any(str(f).startswith("nvidia/cu13/") for f in (d.files or [])))   # the CUDA 13 wheels' shared include/lib root
    if stack:
        out.append(name)
print(json.dumps(sorted(set(out))))
"""


def purge_cuda13(cfg, py, use_uv):
    """Kaggle's image carries a CUDA 13 Python stack; a CUDA 12 run installs its own on top, and the leftovers win (NVRTC
    reads nvidia/cu13/include, JAX loads the 13 plugin). Remove the image's CUDA 13 packages before installing anything."""
    if cfg.cuda != "12":
        return
    found = sh(py, "-c", CUDA13_FINDER, capture=True)
    names = json.loads(found.stdout or "[]") if found.returncode == 0 else []
    print("CUDA 13 packages removed from the image:", ", ".join(names) or "none", flush=True)
    if names:
        cmd = ([sys.executable, "-m", "uv", "pip", "uninstall", "--python", py] if use_uv else [py, "-m", "pip", "uninstall", "-y"])
        if sh(*cmd, *names) != 0:
            raise SystemExit("could not remove the image's CUDA 13 packages")


def read_url(url):
    """The text at a public URL (GitHub's API and raw files; no token is ever sent)."""
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "hawk-kaggle-kernel"}), timeout=60) as r:
        return r.read().decode()


def backend_release(tag):
    """The pre-release of the backends repository named ``tag``, or its newest pre-release when ``tag`` is empty. A release
    that is not marked pre-release is refused: a release is installed from PyPI, which is the other source."""
    api = f"https://api.github.com/repos/{OWNER}/{BACKENDS_REPO}/releases"
    if tag:
        release = json.loads(read_url(f"{api}/tags/{tag}"))
    else:
        found = [r for r in json.loads(read_url(f"{api}?per_page=30")) if r["prerelease"] and not r["draft"]]
        if not found:
            raise SystemExit(f"{BACKENDS_REPO} has no pre-release to install the backends from")
        release = found[0]
    if not release["prerelease"] or release["draft"]:
        raise SystemExit(f"{BACKENDS_REPO} release {release['tag_name']} is not a pre-release: use source pypi")
    return release


def wheel_assets(release):
    """(name, url) of the wheels of the release that this machine can take."""
    found = [(a["name"], a["browser_download_url"]) for a in release["assets"]
             if a["name"].endswith(".whl") and all(part in a["name"] for part in WHEEL_PLATFORM)]
    if not found:
        raise SystemExit(f"{BACKENDS_REPO} release {release['tag_name']} has no {'/'.join(WHEEL_PLATFORM)} wheel")
    return found


def companions(ref):
    """{repository: ref} of the backends repository's .github/companions at ``ref``: the checkouts its wheels were built from."""
    text = read_url(f"https://raw.githubusercontent.com/{OWNER}/{BACKENDS_REPO}/{ref}/.github/companions")
    return dict(line.split()[:2] for line in text.splitlines() if line.strip() and not line.startswith("#"))


def clone(repo, ref, dest):
    """A checkout of a public repository at a branch or tag; the history comes with it (blobless), because hawk's version is
    its newest tag."""
    if dest.exists():
        return
    if sh("git", "clone", "-q", "--filter=blob:none", "--branch", ref, f"{ORG}/{repo}.git", dest) != 0:
        raise SystemExit(f"could not clone {repo} at {ref}")
    print(repo, subprocess.run(["git", "-C", dest, "log", "--oneline", "-1"], capture_output=True, text=True).stdout.strip())


def install(cfg, py, use_uv, work, hawk_src):
    purge_cuda13(cfg, py, use_uv)
    cu = f"cuda{cfg.cuda}"
    # the extras of hawk state what it needs: the CUDA packages, the JAX floor of its bridge, the embedded-c backend
    extras = f"{cu},jax,embedded-c"
    others = [f"jax[{cu}]", "torch", "warp-lang", "numpy", "scipy", f"cupy-cuda{cfg.cuda}x",
              "pytest", "nbclient", "ipykernel", "nbformat", "matplotlib"]
    if cfg.source == "pypi":
        pin = f"=={cfg.version}" if cfg.version else ""
        rc = pip(py, use_uv, *torch_index(cfg), f"raptor-hawk[{extras}]{pin}", *others)
    else:
        release = backend_release(cfg.aerie_ref)
        tag = release["tag_name"]
        wheels = work / "backend_wheels"
        wheels.mkdir()
        for name, url in wheel_assets(release):
            urllib.request.urlretrieve(url, wheels / name)
        pins = companions(tag)
        print(f"backends pre-release {tag}; built from", ", ".join(f"{k} {v}" for k, v in sorted(pins.items())), flush=True)
        for name, var in (("aether", "HAWK_AETHER_INCLUDE"), ("eagle", "HAWK_EAGLE_INCLUDE")):
            clone(name, pins[name], work / "src" / name)
            os.environ[var] = str(work / "src" / name)
        rc = pip(py, use_uv, "--find-links", wheels, *torch_index(cfg), f"{hawk_src}[{extras}]", *others)
    if rc != 0:
        raise SystemExit("install failed (see the pip output above)")


JAX_CHECK = 'import jax; d = jax.devices(); print("jax devices:", d); assert d[0].platform == "gpu"'
NV_DIRS = ("import nvidia, os; p = list(nvidia.__path__)[0]; print(os.pathsep.join(sorted("
           "os.path.join(p, d, 'lib') for d in os.listdir(p) if os.path.isdir(os.path.join(p, d, 'lib')))))")


def check_jax(py):
    if sh(py, "-c", JAX_CHECK) == 0:
        return
    # A system CUDA earlier on LD_LIBRARY_PATH can hide the env's own NVIDIA libraries.
    r = sh(py, "-c", NV_DIRS, capture=True)
    if r.returncode == 0 and r.stdout.strip():
        os.environ["LD_LIBRARY_PATH"] = r.stdout.strip() + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
        if sh(py, "-c", JAX_CHECK) == 0:
            print("JAX sees the GPU after putting the env's NVIDIA libraries first")
            return
    print("LD_LIBRARY_PATH =", os.environ.get("LD_LIBRARY_PATH"))
    sh("bash", "-c", "ls /usr/local/cuda*/lib64/libnvJitLink* /usr/local/cuda*/lib64/libcusparse* 2>&1 | head")
    raise SystemExit("JAX does not see the GPU, even with the env's NVIDIA libraries first")


def versions(py):
    code = ("import importlib.metadata as m, json\nout = {}\n"
            f"for n in {FAMILY!r}:\n"
            "    try: out[n] = m.version(n)\n"
            "    except m.PackageNotFoundError: pass\n"
            "print(json.dumps(out))")
    r = sh(py, "-c", code, capture=True)
    try:
        v = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {}
    return {"hawk": v.get("raptor-hawk"), "backend": v.get("raptor-backend"), "backend cpu": v.get("raptor-backend-cpu"),
            "backend cuda": v.get("raptor-backend-cuda"), "jax": v.get("jax"), "jaxlib": v.get("jaxlib"),
            "torch": v.get("torch"), "cupy": v.get("cupy-cuda13x") or v.get("cupy-cuda12x")}


def pin_family(py, work):
    """A notebook's setup cell runs `pip install --upgrade raptor-hawk ...`: constrain the family to what is
    installed, so a prerelease build or a pinned release is not replaced by PyPI's newest."""
    code = ("import importlib.metadata as m\nfor n in ('raptor-hawk', 'raptor-backend', 'raptor-backend-cpu', 'raptor-backend-cuda'):\n"
            "    try: print(f'{n}=={m.version(n)}')\n    except m.PackageNotFoundError: pass")
    path = work / "family_constraints.txt"
    path.write_text(sh(py, "-c", code, capture=True).stdout)
    os.environ["PIP_CONSTRAINT"] = str(path)


def table_of(rows):
    return {"PASS": sum(r["status"] == "PASS" for r in rows), "FAIL": sum(r["status"] == "FAIL" for r in rows),
            "SKIP": sum(r["status"] == "SKIP" for r in rows)}


def run_notebooks(cfg, py, work, roots, result, out):
    """Every notebook of the checkouts in ``roots`` (repo name -> path; 'site' = the site repository): the first alone
    (its setup cell installs the GPU extras the rest reuse), then one per GPU at a time with an equal share of the CPU
    cores, and last, alone with every GPU, those that place work on GPUs themselves (they set CUDA_VISIBLE_DEVICES).
    result.json is rewritten after each one, so a kernel that dies still shows what ran."""
    sys.path.insert(0, str(roots["site"]))  # raptor_docs, the family's docs tooling, lives in the site checkout
    from raptor_docs.nb import discover, hosted as nb_hosted, run_gate as nb_run_gate
    found = discover({r: roots[r] for r in ("site", "hawk")})
    todo = [(repo, p, p.relative_to(roots[repo] / ("notebooks" if repo == "site" else "docs/content")))
            for repo, nbs in found.items() for p in nbs if cfg.only in p.as_posix()]
    header(f"{len(todo)} notebooks: " + ", ".join(f"{r} {len(n)}" for r, n in found.items()))
    nb_run_gate.list_notebooks({r: [p for p in n if cfg.only in p.as_posix()] for r, n in found.items()})
    pin_family(py, work)
    server = nb_hosted.start_mirror({"hawk": roots["hawk"]}, work)  # the setup cells' helper files come from this checkout
    os.environ.update(RAPTOR_RAW_BASE=f"http://127.0.0.1:{server.server_address[1]}", RAPTOR_REF="local",
                      NB_HOSTED_GPU="1", NB_HOSTED_CELL_TIMEOUT=str(cfg.nb_timeout))
    if cfg.source == "prerelease":
        os.environ["RAPTOR_PRE"] = "1"
    if cfg.local:  # a local run is not on Kaggle: select the setup cells' Kaggle branch, as the real kernel does
        os.environ.setdefault("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    rows = []
    result.update(status="incomplete", reason="notebooks still running", discovered=len(todo), notebooks=rows)
    lock = threading.Lock()

    def one(item, extra):
        repo, path, rel = item
        status, msg, tail, secs = nb_hosted.run_notebook(py, work / "kernels", path, dict(os.environ, **extra),
                                                         cfg.nb_timeout)
        with lock:   # one notebook's report at a time, and result.json after each
            header(f"notebook: {repo}/{rel}" + (f" (GPU {extra['CUDA_VISIBLE_DEVICES']})" if extra else ""))
            print(f"{status} {repo}/{rel} [{secs} s] {msg}", flush=True)
            if tail:
                print("\n".join(tail), flush=True)
            rows.append({"name": f"{repo}/{rel}", "status": status, "seconds": secs, "reason": msg, "error": tail})
            write_result(out, result, quiet=True)

    slots = gpu_slots()
    whole = [t for t in todo if "CUDA_VISIBLE_DEVICES" in t[1].read_text(encoding="utf-8")]
    shared = [t for t in todo if t not in whole]
    for item in shared[:1]:
        one(item, {})
    if len(slots) > 1:
        free = list(slots)
        free_lock = threading.Lock()

        def on_a_gpu(item):
            with free_lock:
                gpu = free.pop()
            try:
                one(item, slot_env(gpu, slots))
            finally:
                with free_lock:
                    free.append(gpu)

        with ThreadPoolExecutor(len(slots)) as pool:
            list(pool.map(on_a_gpu, shared[1:]))
    else:
        for item in shared[1:]:
            one(item, {})
    for item in whole:
        one(item, {})
    server.shutdown()
    counts = table_of(rows)
    ok = counts["FAIL"] == 0 and counts["PASS"] > 0 and len(rows) == len(todo)
    result.update(status="pass" if ok else "fail", counts=counts)
    result.pop("reason", None)
    if not ok and not counts["FAIL"]:
        result["reason"] = "no notebook passed" if todo else "no notebooks found"
    return ok


def junit_summary(path):
    """Counts and the failed test ids of a junit file, or None when pytest wrote none."""
    s = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "failed": []}
    if not path.exists():
        return None
    for suite in ET.parse(path).getroot().iter("testsuite"):
        for k in ("tests", "failures", "errors", "skipped"):
            s[k] += int(suite.get(k, 0))
        for case in suite.iter("testcase"):
            if case.find("failure") is not None or case.find("error") is not None:
                s["failed"].append(f"{case.get('classname')}::{case.get('name')}")
    return s


def run_tests(py, hawk_src, work, result):
    """The rows hawk marks `gpu`, then its wide-value placement checks on the card (the two steps of `make gate-gpu`), against the
    installed wheels: from a copy of the suite outside the checkout, as the release workflow runs it, so the checkout's own
    ``hawk`` folder (no compiled extension) cannot shadow the install. Skipped rows are not passes: a run in which every row
    skipped (no card, no cupy) fails."""
    suite = work / "suite"
    suite.mkdir()
    shutil.copytree(hawk_src / "tests", suite / "tests")
    shutil.copytree(hawk_src / "tools", suite / "tools")  # tests marked repo_local import a tool at module level
    shutil.copy2(hawk_src / "pyproject.toml", suite / "pyproject.toml")
    xml = work / "junit_gpu.xml"
    header("pytest: -m gpu")
    rc = sh(py, "-m", "pytest", "tests", "-m", "gpu and not repo_local", "-v", "-rs", "-p", "no:cacheprovider",
            "--basetemp", work / "pytest_tmp", "-W", "error::pytest.PytestUnknownMarkWarning", f"--junitxml={xml}", cwd=suite)
    header("wide-value placement checks")
    wide = sh(py, "tests/test_wide_placement.py", "gpu", cwd=suite)
    summary = junit_summary(xml)
    if summary is None:
        result.update(status="fail", reason=f"no junit file (pytest exit {rc})")
        return False
    ran = summary["tests"] - summary["skipped"]
    ok = rc == 0 and wide == 0 and ran > 0
    result.update(status="pass" if ok else "fail", junit={k: summary[k] for k in ("tests", "failures", "errors", "skipped")},
                  failed_tests=summary["failed"])
    if wide:
        result["failed_tests"].append("tests/test_wide_placement.py gpu")
    if ran == 0:
        result["reason"] = "every gpu row skipped"
    return ok


def write_result(out, result, quiet=False):
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if quiet:
        return
    print("\nresult:", json.dumps({k: result[k] for k in ("status", "reason") if k in result}))


def checkouts(cfg, work):
    """{'hawk': path, 'site': path} of the sources the run reads: the local ones with --local, else clones at the given refs."""
    if cfg.local:
        if not cfg.hawk_src or (cfg.mode == "notebooks" and not cfg.site_src):
            raise SystemExit("--local needs --hawk-src, and --site-src in notebooks mode")
        roots = {"hawk": pathlib.Path(cfg.hawk_src)}
        if cfg.site_src:
            roots["site"] = pathlib.Path(cfg.site_src)
        return roots
    src = work / "src"
    src.mkdir(exist_ok=True)
    clone("hawk", cfg.hawk_ref, src / "hawk")
    roots = {"hawk": src / "hawk"}
    if cfg.mode == "notebooks":
        clone(SITE_REPO, cfg.site_ref, src / SITE_REPO)
        roots["site"] = src / SITE_REPO
    return roots


def main():
    cfg = settings()
    out = pathlib.Path(cfg.out or ("./out" if cfg.local else "/kaggle/working"))
    temp_root = "/kaggle/temp" if not cfg.local and pathlib.Path("/kaggle/temp").is_dir() else None
    work = pathlib.Path(tempfile.mkdtemp(prefix="hawk_gpu_", dir=temp_root))
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    header("driver and GPU")
    sh("nvidia-smi")
    driver, gpu = driver_info()
    header("python")
    print(sys.version)
    result = {"status": "fail", "python": ".".join(map(str, sys.version_info[:3])), "driver": driver, "gpu": gpu,
              "cuda": None if cfg.local else cfg.cuda, "source": cfg.source, "mode": cfg.mode, "versions": {}}
    if not cfg.local and cfg.cuda == "13" and driver and int(driver.split(".")[0]) < 580:
        result.update(status="skip", reason=f"CUDA 13 needs driver 580 or newer; this machine has {driver}")
        write_result(out, result)
        return 0
    if not cfg.local and not driver:
        result["reason"] = "no NVIDIA driver visible: the kernel did not get a GPU"
        write_result(out, result)
        return 1
    header("test sources")
    roots = checkouts(cfg, work)
    header("environment")
    py, use_uv = make_env_python(cfg, work)
    if not cfg.local:
        install(cfg, py, use_uv, work, roots["hawk"])
    result["versions"] = versions(py)
    print(json.dumps(result["versions"], indent=2))
    header("JAX sees the GPU")
    try:
        check_jax(py)
    except SystemExit as e:
        result["reason"] = str(e)
        write_result(out, result)
        return 1
    if cfg.mode == "notebooks":
        ok = run_notebooks(cfg, py, work, roots, result, out)
    else:
        ok = run_tests(py, roots["hawk"], work, result)
    write_result(out, result)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
