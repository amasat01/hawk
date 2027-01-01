% Written by docs/generate/gen_errors.py; do not edit by hand.

# Errors and refusals

When hawk cannot do what you asked, it stops with a refusal that names the thing and the way out. This page tells you which
classes to catch, how a message is laid out, and what each build setting accepts.

## The classes

Catch `hawk.HawkError` to catch every refusal, whether hawk raised it or a compiled backend library did. The others are
narrower; each one is also a `HawkError`, except `LayoutWarning`, which is a warning and not a refusal.

| Class | Is also | What it is |
| --- | --- | --- |
| `hawk.errors.BufferRequirementError` | `HawkError` | A buffer failed a `hawk.Requirements` check; the message has one `"<check>: required <want>, got <have>"` clause for each check that failed. |
| `hawk.errors.FloatModeError` | `HawkError`, `TypeError`, `ValueError` | A call's floating arrays name no single float32/float64 build. |
| `hawk.errors.HawkError` |  | A refusal, with a sentence that names the thing and the way out. |
| `hawk.errors.LayoutWarning` | `UserWarning` | A bridge copied a caller's array to fit the kernel: a sample-major array made component-major, a non-contiguous array made contiguous, or a float array cast up to the call's mode. Filterable like any warning; `warnings.filterwarnings("error", category=LayoutWarning)` makes every such copy an error. |
| `hawk.errors.SettingError` | `HawkError`, `ValueError` | A build setting outside its allowed values: a `hawk.HawkError` and a `ValueError` (both are caught). |
| `hawk.errors.ShapeError` | `HawkError`, `ValueError` | A call whose arrays' shapes or layout fit no reading: a `HawkError` that a caller of a bridge may also catch as the `ValueError` a shape check raises. |
| `hawk.errors.ToolchainAbsentError` | `HawkError` | The machine lacks a tool a build needs; `toolchain` names which, as a library states it. |

A refusal has a `code`, a short word a caller may act on. It is `None` when hawk raised the refusal itself. A refusal a
backend library sends keeps the library's word, and the word `tool_absent` becomes a `ToolchainAbsentError`, whose
`toolchain` says which backend lacks its tools; that error's `code` is `None`.

`ShapeError` comes from the framework bridges. A direct call of a kernel whose arrays fit no reading, a three-dimensional
array for a per-sample value for instance, is a plain `HawkError`.

```python
try:
    plan = hawk.deploy(my_kernel)
except hawk.ToolchainAbsentError as absent:
    print("install the tools for", absent.toolchain)
except hawk.HawkError as refusal:
    print(refusal.code, refusal)
```

## Reading a message

A message starts with what refused. Four openings are worth knowing:

- `kernel 'name': ...` The refusal came while hawk was tracing or building that kernel. What follows says what in its
  body it could not spell.
- `the <backend> backend refuses <step>: ...` A compiled backend library said no, and what follows is its own sentence.
  The step is what was asked, for instance `machine`, the question of what the machine can build with.
- `<backend>: ...` The backend's tools are missing on this machine. This is a `ToolchainAbsentError`.
- `<name>: <word>= is not taken; ...` The call used a keyword that an earlier release took. What follows says what to
  write instead.

## Build settings

A `hawk.build_settings.BuildSettings` has its words checked as soon as it is made, and a value outside what they allow is a
`SettingError`, which is also a `ValueError`. The other settings are checked when a build takes them. These settings take one
of a few words:

| Setting | Allowed values |
| --- | --- |
| `emit_form` | `auto`, `static`, `rolled` |
| `linalg_form` | `auto`, `thread`, `team` |
| `wide_form` | `auto`, `thread`, `team` |

`launch_bounds` is two positive whole numbers, `(threads, blocks_per_sm)`; `hawk.build` refuses any other value. `fold_rows` is
a whole number of rows. `fast_entries` and `auto_segmented_set` are `True` or `False`. The `contraction` setting does not exist; asking for it is refused with this sentence:

> contraction is not a build setting: the backend's facts choose, per scalar type and architecture, whether a dense contraction runs as the kernel's own loop or as a matrix product

Every setting, with what it sets, and every key of a description are on [Build settings and description keys](build-settings.md).
