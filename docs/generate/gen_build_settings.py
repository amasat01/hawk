# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Write the page on build settings and description keys: every key of a ``BuildSettings`` and every key a unit's description
can hold, each with what it says.

The settings keys are read from the fields of ``BuildSettings`` and the words each may take from the tuples of
``hawk/build_settings.py``, so a field added to the code without a sentence here stops this generator, and a sentence for a field
the code no longer has does too. The description is stated by the backends, not by hawk: ``tests/test_build_settings_page.py``
compares the keys of this page with the keys live descriptions state and, where the description schema file is at hand, with the
schema. Run ``python docs/generate/gen_build_settings.py`` to write the page and add ``--check`` to fail when the committed page
is stale.
"""

from __future__ import annotations

import ast
import sys

from _source import PACKAGE, assigned, escape_cell, parse, run

PAGE = "build-settings.md"

#: What each field of ``BuildSettings`` sets, in a reader's words.
SETTING_MEANING = {
    "emit_form": "How a product, dot, sum or norm is spelled: `static` writes every site as the unrolled expression, `rolled` writes every site that has a loop form as its loop (the compiler builds faster, and a fold or result of any size builds), and `auto` picks per site.",
    "linalg_form": "How per-sample linear algebra is worked: `thread` keeps every matrix in one sample (refused above the target's size limit), `team` runs every factorisation as a team stage whatever its size, and `auto` picks by size.",
    "wide_form": "Where a per-sample value wider than a thread's registers lives: `thread` keeps it in the sample's own registers and local memory, `team` gives a warp to each sample for the kernels that have a rule for it (the others build as `auto`), and `auto` lets the backend's facts place each value.",
    "contraction": "Not a setting. Asking for it is refused by name: the backend's facts choose, per scalar type and architecture, how a dense contraction runs.",
    "launch_bounds": "`(threads, blocks_per_sm)`, two positive whole numbers, for a device kernel.",
    "fold_rows": "A whole number: the rows per warp forced in every cell-sum kernel. Unset leaves the library's own value.",
    "fast_entries": "`True` builds the device unit's fast entry points.",
    "auto_segmented_set": "`True` builds, beside the fused unit, the units of the segmented form of every automatic dispatch group, which a runner needs to choose between them as the run goes.",
}

#: What the fields that take no set of words take instead.
OTHER_WORDS = {
    "contraction": "none: refused",
    "launch_bounds": "two positive whole numbers",
    "fold_rows": "a whole number",
    "fast_entries": "`True` or `False`",
    "auto_segmented_set": "`True` or `False`",
}

#: Each key of a description: what it says, and whether a host build states it on a kernel of plain arrays (``yes``) or only on
#: the units that have the thing it describes (``no``).
DESCRIPTION = {
    "address_bytes": ("The width of an element index of the unit, in bytes.", True),
    "adjoint_like": (
        "Of a reverse derivative: the gradients accumulated at the indices of a looked-up array, each with the input it belongs to.",
        False,
    ),
    "arg_dtypes": ("The wire type of each slot, by name.", True),
    "arg_mirrors": ("The mirror each slot is passed as, by name.", True),
    "arg_shapes": (
        "The flat length of each per-sample slot, by name; `null` for an array whose length is known at run time.",
        True,
    ),
    "arg_spec": ("The slots in binding order, each as `[role, name]`.", True),
    "arg_widths": ("The flat width of each per-sample slot, by name.", True),
    "broadcast": (
        "The broadcast pattern of each array the kernel reads through a broadcast, by name.",
        False,
    ),
    "buffers": ("The read-only lookup buffers; a build states an empty list.", True),
    "cell_plane": (
        "The name of the reserved array that holds the cell of each sample, when the unit has one.",
        False,
    ),
    "cell_row": (
        "A member the lowering states when the unit has it; its value is not checked when the description is read.",
        False,
    ),
    "cells": (
        "The cell sums of the unit, by array name: the operation, position and columns of each.",
        False,
    ),
    "companions": (
        "The compensation arrays of the unit, each with the array it compensates.",
        False,
    ),
    "contractions": (
        "A member the lowering states when the unit has it; its value is not checked when the description is read.",
        False,
    ),
    "cotangent_of": (
        "Of a reverse derivative: each seed array with the output it seeds.",
        False,
    ),
    "counts": ("The count arrays of the unit, each with the array it counts.", False),
    "derivative": (
        "Of a derivative unit: which derivative of which kernel it is.",
        False,
    ),
    "derived": (
        "On the unit a runtime loads: the records of the derived kernels built with it.",
        False,
    ),
    "digest": ("The digest of the unit's body.", True),
    "dispatch": (
        "The dispatch groups of the body; an empty list when it has none.",
        True,
    ),
    "dispatch_costs": (
        "The cost figures the build stored for the choice between dispatch forms; each is `null` when the answer stated none (read it with `hawk.runtime.dispatch_costs`).",
        True,
    ),
    "door_made": (
        "The slots the runtime makes and binds itself, so that no caller binds them.",
        False,
    ),
    "entry_counts_finished": (
        "`True` when the unit counts the samples it finishes at its entry.",
        False,
    ),
    "exec_access": (
        "How the body touches sample-local data and cross-sample data.",
        True,
    ),
    "exec_op": (
        "A member the lowering states when the unit has it; its value is not checked when the description is read.",
        False,
    ),
    "finish": (
        "Of a unit that finishes samples: its mask, its counter and its step count (a fixed number, or `auto` with its cap).",
        False,
    ),
    "fp64_ops_ir": (
        "Of a unit that finishes samples: the count of double-precision operations in one step.",
        False,
    ),
    "gather_mats": ("The matrices the unit gathers, by array name.", False),
    "gradient_of": (
        "Of a reverse derivative: each gradient array with the input it is the gradient of.",
        False,
    ),
    "held_slots": (
        "The slots of the unit's held arrays (`hd0`, `hd1`, ...): the entry makes each array and binds its slot, so `slots` does not list them.",
        False,
    ),
    "host_scratch_bytes": (
        "The bytes of scratch each host thread holds for the unit; `0` when the function keeps every row in its own frame.",
        True,
    ),
    "index_planes": ("The arrays the kernel reads as indices.", False),
    "kernel": ("The entry-point name of the unit.", True),
    "keyed": ("The keyed arrays the runtime owns between stages, by name.", False),
    "lanes": (
        "A member the lowering states when the unit has it; its value is not checked when the description is read.",
        False,
    ),
    "launch": (
        "The launch shape of the unit: its sample space, the label and extent of each axis.",
        True,
    ),
    "loads": (
        "The backend whose runtime loads the unit, as a user reads its name.",
        True,
    ),
    "local_arrays": (
        "The values a host unit keeps in local arrays of its generated function instead of held arrays; stated only when it keeps some.",
        False,
    ),
    "mutables": (
        "The writable per-sample slots, each with its name, type, width and default.",
        True,
    ),
    "next_of": (
        "Of a step derivative: each next-value array with the array it carries.",
        False,
    ),
    "param_planes": ("The arrays the unit binds that hold a parameter.", False),
    "param_shapes": (
        "The natural shape of each shared parameter the unit binds, by name.",
        False,
    ),
    "params": ("The uniform scalar parameters.", True),
    "plane_axes": (
        "Of each output array declared with named axes: its payload shape and the axes it is bound over.",
        False,
    ),
    "plane_meta": ("The notes of each annotated array, by name.", False),
    "plane_names": (
        "Of each array whose name joins a group to a wire name: the group and the wire.",
        False,
    ),
    "plane_outputs": ("The names of the slots that are array outputs.", True),
    "planes": (
        "Every array the kernel binds, over all its stages and group members, sorted.",
        True,
    ),
    "planes_written": ("The arrays the unit writes, sorted.", True),
    "precision": ("The real scalar type the unit was lowered for.", True),
    "reads_first": ("The arrays the kernel reads before it writes them, sorted.", True),
    "records": (
        "The parameters grouped as records, each with the field and array of every member.",
        False,
    ),
    "refine_planes": (
        "Of a unit that locates a stop inside its step: the start-time and step-fraction arrays.",
        False,
    ),
    "rows": (
        "The parameters grouped as rows, each with the field and array of every member.",
        False,
    ),
    "run_stores": ("The arrays stored once for the whole run.", False),
    "scatter_chunks": ("The chunk cap of the kernel's ordered scatters.", False),
    "slot_shapes": ("The static shape of each slot, by name.", True),
    "slots": ("The slot names of the unit.", True),
    "sorted_inputs": ("The inputs declared sorted.", False),
    "source": (
        "A member the lowering states when the unit has it; its value is not checked when the description is read.",
        False,
    ),
    "stages": ("Of a cut kernel: one record per stage, in order.", False),
    "step_ops": (
        "Of a unit that finishes samples: the count of operations in one step.",
        False,
    ),
    "steps_plane": (
        "The name of the reserved array that holds the steps per launch of a fused loop.",
        False,
    ),
    "tangent_of": (
        "Of a forward derivative: each tangent array with the array it is the tangent of.",
        False,
    ),
    "targets": (
        "What each target made of the unit, by target id (see the next table).",
        True,
    ),
    "team_planes": ("The scratch arrays the team stages work on, by name.", False),
    "terminated_readonly": ("Whether the kernel only reads the terminated mask.", True),
    "time_planes": (
        "Of a unit that locates a stop inside its step: the time array and the step array.",
        False,
    ),
    "unused_planes": ("The declared arrays the unit never binds.", False),
    "winners": (
        "The winner arrays of the unit, each with the array it is the winner of.",
        False,
    ),
    "wide_inputs": ("The names of the slots that take a wide input.", True),
    "zeroed_outputs": (
        "The array outputs a call may make itself, zeroed, when the caller leaves them out.",
        True,
    ),
}

#: Each key of ``targets[<id>]``, the record of what one target made of the unit.
TARGET_KEYS = {
    "entry": "The entry the target's code is called by, when it has one.",
    "box": "The target's thread box, `null` when it has none.",
    "steps_reverse": "The target's table of reverse steps, `null` for none.",
    "facts": "The facts the serving library states of the unit, by name.",
    "block": "The threads of a block of a form only this target's library writes.",
    "team": "The team of that block: threads, lanes and warps.",
    "plan": "The members of the description this target states in place of the shared ones.",
    "format": "The format of what the target's build made.",
    "figures": "The figures the build's tools stated.",
    "measured": "What the build measured of the launch; `null` when it measured nothing.",
    "stated": "What the target's machine stated of itself for the build.",
    "seconds": "The seconds the build call took.",
    "complaint": "What the compiler said while the build succeeded.",
}


def _fields(tree: ast.Module) -> list[str]:
    """The field names of the class ``BuildSettings``, in the order the class states them."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "BuildSettings":
            return [
                item.target.id
                for item in node.body
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
            ]
    raise SystemExit("hawk/build_settings.py has no class BuildSettings")


def _choices(tree: ast.Module) -> dict[str, tuple[str, ...]]:
    """``{setting: its words}`` of the table ``CHOICES``, with each tuple read from its own assignment."""
    table = assigned(tree, "CHOICES")
    choices = {}
    for key, value in zip(table.args[0].keys, table.args[0].values):
        choices[key.value] = tuple(ast.literal_eval(assigned(tree, value.id)))
    return choices


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """A Markdown table of ``rows`` under ``header``."""
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines += [
        "| " + " | ".join(escape_cell(cell) for cell in row) + " |" for row in rows
    ]
    return "\n".join(lines)


def build() -> str:
    """The text of the page."""
    tree = parse(PACKAGE / "build_settings.py")
    fields = _fields(tree)
    if set(fields) != set(SETTING_MEANING):
        raise SystemExit(
            f"BuildSettings has the fields {sorted(fields)} but gen_build_settings.py explains {sorted(SETTING_MEANING)}; "
            "write the sentence for each new field and delete it for each one no longer there"
        )
    choices = _choices(tree)
    settings = [
        (
            f"`{name}`",
            ", ".join(f"`{word}`" for word in choices[name])
            if name in choices
            else OTHER_WORDS[name],
            SETTING_MEANING[name],
        )
        for name in fields
    ]
    description = [
        (f"`{key}`", "yes" if plain else "", DESCRIPTION[key][0])
        for key, plain in ((k, DESCRIPTION[k][1]) for k in sorted(DESCRIPTION))
    ]
    targets = [(f"`{key}`", meaning) for key, meaning in TARGET_KEYS.items()]
    return f"""\
% Written by docs/generate/gen_build_settings.py; do not edit by hand.

# Build settings and description keys

## Build settings

`hawk.build_settings.BuildSettings` holds the settings that steer code generation and compilation as one explicit value. Pass it
as `settings=` to `hawk.build`. A field left unset is the build's default. A word outside what a field allows is a `SettingError`
the moment the settings are made. A key no target of the build accepts is refused by name when the build asks: with the host
target, `launch_bounds`, `fold_rows` and `fast_entries` are refused, and so is `wide_form="team"`, because each target's backend
states which keys and words it accepts.

{_table(("Setting", "Words", "What it sets"), settings)}

## The description of a unit

A description is the plain dict in which a backend states what it built for one unit: `hawk.artifact.describe` returns it before
a build, and each artifact of a build carries it as `description`. Its keys are listed here. The second column says whether a
host build states the key on a kernel of plain arrays; every other key appears only on the units that have the thing it
describes, and a key that is absent means the unit has none of it.

{_table(("Key", "On a plain kernel", "What it says"), description)}

## The record of one target

`description["targets"]` maps each target id to the record of what that target made of the unit. A target states `entry`, `box`,
`steps_reverse` and `facts` itself; the other keys appear when the target's library states them or after a build published.

{_table(("Key", "What it says"), targets)}
"""


if __name__ == "__main__":
    sys.exit(run("gen_build_settings.py", PAGE, build))
