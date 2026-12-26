% Written by docs/generate/gen_environment.py; do not edit by hand.

# Environment variables

These are the environment variables hawk reads. None is needed: each has a default. Set one in your shell before you start
Python, or in `os.environ` before you first use hawk.

## Read by hawk

| Variable | What it does |
| --- | --- |
| `HAWK_BACKEND_PATH` | Folders to look for backends in, separated the way `PATH` is. They are searched after the backends that installed packages declare. |
| `HAWK_CACHE_DIR` | The folder built kernels are stored in. When it is not set, the folder is `hawk` inside `XDG_CACHE_HOME`. |
| `HAWK_CHECK_SORTED` | Set to any non-empty value to have every bind check that the inputs declared `Sorted` are sorted. Without it, the declaration is taken on trust. |
| `HAWK_TEAM_THREADS` | A whole number of threads to use in every team stage of a build. `0`, or not set, leaves each stage its own size. |
| `XDG_CACHE_HOME` | The standard folder for caches. hawk stores built kernels in `hawk` inside it, unless `HAWK_CACHE_DIR` is set; when it is not set either, the folder is `~/.cache/hawk`. |

## Read by the backend libraries

hawk does not read these. The compiled libraries do, and hawk's refusal when no compiler is found lists them in this order.

| Variable | What it does |
| --- | --- |
| `HAWK_CXX` | The C++ compiler for the host target, which must speak C++23. It is tried first. |
| `CXX` | The C++ compiler for the host target when `HAWK_CXX` is not set. After it comes `g++` on `PATH`. |
