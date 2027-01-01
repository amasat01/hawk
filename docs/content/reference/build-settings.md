% Written by docs/generate/gen_build_settings.py; do not edit by hand.

# Build settings and description keys

## Build settings

`hawk.build_settings.BuildSettings` holds the settings that steer code generation and compilation as one explicit value. Pass it
as `settings=` to `hawk.build`. A field left unset is the build's default. A word outside what a field allows is a `SettingError`
the moment the settings are made. A key no target of the build accepts is refused by name when the build asks: with the host
target, `launch_bounds`, `fold_rows` and `fast_entries` are refused, and so is `wide_form="team"`, because each target's backend
states which keys and words it accepts.

| Setting | Words | What it sets |
| --- | --- | --- |
| `emit_form` | `auto`, `static`, `rolled` | How a product, dot, sum or norm is spelled: `static` writes every site as the unrolled expression, `rolled` writes every site that has a loop form as its loop (the compiler builds faster, and a fold or result of any size builds), and `auto` picks per site. |
| `linalg_form` | `auto`, `thread`, `team` | How per-sample linear algebra is worked: `thread` keeps every matrix in one sample (refused above the target's size limit), `team` runs every factorisation as a team stage whatever its size, and `auto` picks by size. |
| `wide_form` | `auto`, `thread`, `team` | Where a per-sample value wider than a thread's registers lives: `thread` keeps it in the sample's own registers and local memory, `team` gives a warp to each sample for the kernels that have a rule for it (the others build as `auto`), and `auto` lets the backend's facts place each value. |
| `contraction` | none: refused | Not a setting. Asking for it is refused by name: the backend's facts choose, per scalar type and architecture, how a dense contraction runs. |
| `launch_bounds` | two positive whole numbers | `(threads, blocks_per_sm)`, two positive whole numbers, for a device kernel. |
| `fold_rows` | a whole number | A whole number: the rows per warp forced in every cell-sum kernel. Unset leaves the library's own value. |
| `fast_entries` | `True` or `False` | `True` builds the device unit's fast entry points. |
| `auto_segmented_set` | `True` or `False` | `True` builds, beside the fused unit, the units of the segmented form of every automatic dispatch group, which a runner needs to choose between them as the run goes. |

## The description of a unit

A description is the plain dict in which a backend states what it built for one unit: `hawk.artifact.describe` returns it before
a build, and each artifact of a build carries it as `description`. Its keys are listed here. The second column says whether a
host build states the key on a kernel of plain arrays; every other key appears only on the units that have the thing it
describes, and a key that is absent means the unit has none of it.

| Key | On a plain kernel | What it says |
| --- | --- | --- |
| `address_bytes` | yes | The width of an element index of the unit, in bytes. |
| `adjoint_like` |  | Of a reverse derivative: the gradients accumulated at the indices of a looked-up array, each with the input it belongs to. |
| `arg_dtypes` | yes | The wire type of each slot, by name. |
| `arg_mirrors` | yes | The mirror each slot is passed as, by name. |
| `arg_shapes` | yes | The flat length of each per-sample slot, by name; `null` for an array whose length is known at run time. |
| `arg_spec` | yes | The slots in binding order, each as `[role, name]`. |
| `arg_widths` | yes | The flat width of each per-sample slot, by name. |
| `broadcast` |  | The broadcast pattern of each array the kernel reads through a broadcast, by name. |
| `buffers` | yes | The read-only lookup buffers; a build states an empty list. |
| `cell_plane` |  | The name of the reserved array that holds the cell of each sample, when the unit has one. |
| `cell_row` |  | A member the lowering states when the unit has it; its value is not checked when the description is read. |
| `cells` |  | The cell sums of the unit, by array name: the operation, position and columns of each. |
| `companions` |  | The compensation arrays of the unit, each with the array it compensates. |
| `contractions` |  | A member the lowering states when the unit has it; its value is not checked when the description is read. |
| `cotangent_of` |  | Of a reverse derivative: each seed array with the output it seeds. |
| `counts` |  | The count arrays of the unit, each with the array it counts. |
| `derivative` |  | Of a derivative unit: which derivative of which kernel it is. |
| `derived` |  | On the unit a runtime loads: the records of the derived kernels built with it. |
| `digest` | yes | The digest of the unit's body. |
| `dispatch` | yes | The dispatch groups of the body; an empty list when it has none. |
| `dispatch_costs` | yes | The cost figures the build stored for the choice between dispatch forms; each is `null` when the answer stated none (read it with `hawk.runtime.dispatch_costs`). |
| `door_made` |  | The slots the runtime makes and binds itself, so that no caller binds them. |
| `entry_counts_finished` |  | `True` when the unit counts the samples it finishes at its entry. |
| `exec_access` | yes | How the body touches sample-local data and cross-sample data. |
| `exec_op` |  | A member the lowering states when the unit has it; its value is not checked when the description is read. |
| `finish` |  | Of a unit that finishes samples: its mask, its counter and its step count (a fixed number, or `auto` with its cap). |
| `fp64_ops_ir` |  | Of a unit that finishes samples: the count of double-precision operations in one step. |
| `gather_mats` |  | The matrices the unit gathers, by array name. |
| `gradient_of` |  | Of a reverse derivative: each gradient array with the input it is the gradient of. |
| `held_slots` |  | The slots of the unit's held arrays (`hd0`, `hd1`, ...): the entry makes each array and binds its slot, so `slots` does not list them. |
| `host_scratch_bytes` | yes | The bytes of scratch each host thread holds for the unit; `0` when the function keeps every row in its own frame. |
| `index_planes` |  | The arrays the kernel reads as indices. |
| `kernel` | yes | The entry-point name of the unit. |
| `keyed` |  | The keyed arrays the runtime owns between stages, by name. |
| `lanes` |  | A member the lowering states when the unit has it; its value is not checked when the description is read. |
| `launch` | yes | The launch shape of the unit: its sample space, the label and extent of each axis. |
| `loads` | yes | The backend whose runtime loads the unit, as a user reads its name. |
| `local_arrays` |  | The values a host unit keeps in local arrays of its generated function instead of held arrays; stated only when it keeps some. |
| `mutables` | yes | The writable per-sample slots, each with its name, type, width and default. |
| `next_of` |  | Of a step derivative: each next-value array with the array it carries. |
| `param_planes` |  | The arrays the unit binds that hold a parameter. |
| `param_shapes` |  | The natural shape of each shared parameter the unit binds, by name. |
| `params` | yes | The uniform scalar parameters. |
| `plane_axes` |  | Of each output array declared with named axes: its payload shape and the axes it is bound over. |
| `plane_meta` |  | The notes of each annotated array, by name. |
| `plane_names` |  | Of each array whose name joins a group to a wire name: the group and the wire. |
| `plane_outputs` | yes | The names of the slots that are array outputs. |
| `planes` | yes | Every array the kernel binds, over all its stages and group members, sorted. |
| `planes_written` | yes | The arrays the unit writes, sorted. |
| `precision` | yes | The real scalar type the unit was lowered for. |
| `reads_first` | yes | The arrays the kernel reads before it writes them, sorted. |
| `records` |  | The parameters grouped as records, each with the field and array of every member. |
| `refine_planes` |  | Of a unit that locates a stop inside its step: the start-time and step-fraction arrays. |
| `rows` |  | The parameters grouped as rows, each with the field and array of every member. |
| `run_stores` |  | The arrays stored once for the whole run. |
| `scatter_chunks` |  | The chunk cap of the kernel's ordered scatters. |
| `slot_shapes` | yes | The static shape of each slot, by name. |
| `slots` | yes | The slot names of the unit. |
| `sorted_inputs` |  | The inputs declared sorted. |
| `source` |  | A member the lowering states when the unit has it; its value is not checked when the description is read. |
| `stages` |  | Of a cut kernel: one record per stage, in order. |
| `step_ops` |  | Of a unit that finishes samples: the count of operations in one step. |
| `steps_plane` |  | The name of the reserved array that holds the steps per launch of a fused loop. |
| `tangent_of` |  | Of a forward derivative: each tangent array with the array it is the tangent of. |
| `targets` | yes | What each target made of the unit, by target id (see the next table). |
| `team_planes` |  | The scratch arrays the team stages work on, by name. |
| `terminated_readonly` | yes | Whether the kernel only reads the terminated mask. |
| `time_planes` |  | Of a unit that locates a stop inside its step: the time array and the step array. |
| `unused_planes` |  | The declared arrays the unit never binds. |
| `wide_inputs` | yes | The names of the slots that take a wide input. |
| `winners` |  | The winner arrays of the unit, each with the array it is the winner of. |
| `zeroed_outputs` | yes | The array outputs a call may make itself, zeroed, when the caller leaves them out. |

## The record of one target

`description["targets"]` maps each target id to the record of what that target made of the unit. A target states `entry`, `box`,
`steps_reverse` and `facts` itself; the other keys appear when the target's library states them or after a build published.

| Key | What it says |
| --- | --- |
| `entry` | The entry the target's code is called by, when it has one. |
| `box` | The target's thread box, `null` when it has none. |
| `steps_reverse` | The target's table of reverse steps, `null` for none. |
| `facts` | The facts the serving library states of the unit, by name. |
| `block` | The threads of a block of a form only this target's library writes. |
| `team` | The team of that block: threads, lanes and warps. |
| `plan` | The members of the description this target states in place of the shared ones. |
| `format` | The format of what the target's build made. |
| `figures` | The figures the build's tools stated. |
| `measured` | What the build measured of the launch; `null` when it measured nothing. |
| `stated` | What the target's machine stated of itself for the build. |
| `seconds` | The seconds the build call took. |
| `complaint` | What the compiler said while the build succeeded. |
