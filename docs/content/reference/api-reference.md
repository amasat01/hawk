% Written by docs/generate/gen_api_reference.py; do not edit by hand.

# API reference

Every public name of hawk, listed once, by the place you import it from. Each name opens its own page, written from its
docstring. A name that starts with an underscore is not public and may change in any release.

`import hawk` is light: a name loads the first time you use it. Most names you need sit at the top level, `hawk.kernel`
and `hawk.sum` for instance. The rest sit in the modules below, `hawk.math` for the math functions among them.

## Authoring names

The names a kernel is written with, and the refusal types `HawkError` and `ToolchainAbsentError`.

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.append
   hawk.Fields
   hawk.Grid
   hawk.group
   hawk.HawkError
   hawk.Index
   hawk.Int32
   hawk.kernel
   hawk.Kernel
   hawk.Matrix
   hawk.max
   hawk.mean
   hawk.Meta
   hawk.min
   hawk.Mutable
   hawk.Param
   hawk.Quantity
   hawk.Quat
   hawk.resolve_dispatch
   hawk.Rows
   hawk.Scalar
   hawk.scatter
   hawk.Sorted
   hawk.Staged
   hawk.steps
   hawk.sum
   hawk.Table
   hawk.Tensor
   hawk.Terminated
   hawk.ToolchainAbsentError
   hawk.UInt32
   hawk.Value
   hawk.Vector
   hawk.Wide
   hawk.WideOut
```

## Building, planning and running

The calls from a kernel to a run, and the arrays they use.

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.ActiveSet
   hawk.asarray
   hawk.build
   hawk.chain
   hawk.compact
   hawk.copy
   hawk.deploy
   hawk.derivative_is_current
   hawk.derivative_record
   hawk.DerivativeRecord
   hawk.device_props
   hawk.DeviceKernel
   hawk.emulated_pack
   hawk.emulated_unpack
   hawk.Event
   hawk.fft
   hawk.function
   hawk.Graph
   hawk.GraphComposer
   hawk.GraphPipeline
   hawk.host_step
   hawk.host_threads
   hawk.HostSerial
   hawk.HostTeam
   hawk.import_buffer
   hawk.load
   hawk.matmul
   hawk.native
   hawk.no_winner
   hawk.Partition
   hawk.pinned
   hawk.plan
   hawk.Portion
   hawk.raise_kernel
   hawk.reduce
   hawk.reorder
   hawk.Requirements
   hawk.reverse
   hawk.run
   hawk.sample_position
   hawk.samples_first
   hawk.samples_last
   hawk.scan
   hawk.set_host_threads
   hawk.simulate
   hawk.sort
   hawk.Stream
   hawk.synchronize
   hawk.to_numpy
   hawk.until_done
   hawk.write_derivative
   hawk.write_kernel
   hawk.zeros
```

## Submodules

Modules `hawk` opens for you on first use. Each has its own section below.

```{eval-rst}
.. py:module:: hawk.artifact
.. py:module:: hawk.backends
.. py:module:: hawk.build_settings
.. py:module:: hawk.diff
.. py:module:: hawk.embedded
.. py:module:: hawk.frameworks
.. py:module:: hawk.geometry
.. py:module:: hawk.math
.. py:module:: hawk.runner
.. py:module:: hawk.runtime
.. py:module:: hawk.targets
.. py:currentmodule:: None
```

- `hawk.artifact`
- `hawk.backends`
- `hawk.build_settings`
- `hawk.diff`
- `hawk.embedded`
- `hawk.frameworks`
- `hawk.geometry`
- `hawk.math`
- `hawk.runner`
- `hawk.runtime`
- `hawk.targets`

## `hawk.artifact`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.artifact.Artifact
   hawk.artifact.build_source
   hawk.artifact.Bundle
   hawk.artifact.cache_stats
   hawk.artifact.default_cache_dir
   hawk.artifact.describe
   hawk.artifact.emit_source
   hawk.artifact.read_published
   hawk.artifact.reset
   hawk.artifact.SourceUnit
```

## `hawk.diff`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.diff.ADJOINT_PREFIX
   hawk.diff.CELL_PLANE
   hawk.diff.Derived
   hawk.diff.event_jvp
   hawk.diff.event_vjp
   hawk.diff.jvp
   hawk.diff.param_planes
   hawk.diff.refine_entry
   hawk.diff.step_function
   hawk.diff.step_jvp
   hawk.diff.step_vjp
   hawk.diff.TANGENT_PREFIX
   hawk.diff.tape
   hawk.diff.vjp
   hawk.diff.with_derivative
```

## `hawk.diff.event`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.diff.event.event_guard
   hawk.diff.event.EventGuard
   hawk.diff.event.guard_kernel
   hawk.diff.event.state_guard
```

## `hawk.diff.recording`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.diff.recording.DerivedUnit
   hawk.diff.recording.graph_reverse_unit
   hawk.diff.recording.recording
```

## `hawk.embedded`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.embedded.EmbeddedArtifact
   hawk.embedded.EmbeddedSource
   hawk.embedded.export
   hawk.embedded.render
```

## `hawk.errors`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.errors.BufferRequirementError
   hawk.errors.FloatModeError
   hawk.errors.LayoutWarning
   hawk.errors.SettingError
   hawk.errors.ShapeError
```

## `hawk.ext`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.ext.ATOMIC
   hawk.ext.compensated
   hawk.ext.DEFAULT_GUARD
   hawk.ext.DEFAULT_KIND
   hawk.ext.Guard
   hawk.ext.IndexSet
   hawk.ext.KernelKind
   hawk.ext.Kind
   hawk.ext.operands
   hawk.ext.operation
   hawk.ext.Output
   hawk.ext.PLAIN
   hawk.ext.PlaneType
   hawk.ext.sink_contract
```

## `hawk.frameworks`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.frameworks.Bridge
   hawk.frameworks.BRIDGES
```

## `hawk.frameworks.jax`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.frameworks.jax.function
   hawk.frameworks.jax.KernelFunction
   hawk.frameworks.jax.node
```

## `hawk.frameworks.torch`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.frameworks.torch.function
   hawk.frameworks.torch.TorchFunction
```

## `hawk.frameworks.warp`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.frameworks.warp.function
   hawk.frameworks.warp.WarpFunction
```

## `hawk.geometry`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.geometry.ARRAYS
   hawk.geometry.build_bvh
   hawk.geometry.BVH
   hawk.geometry.BVHTables
   hawk.geometry.closest_hit
```

## `hawk.graph`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.graph.ArrayInfo
   hawk.graph.DriverGraph
   hawk.graph.Edge
   hawk.graph.GraphRecord
   hawk.graph.HostTable
```

## `hawk.graph_builder`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.graph_builder.attach
   hawk.graph_builder.current
   hawk.graph_builder.Recorder
```

## `hawk.math`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.math.abs
   hawk.math.abs2
   hawk.math.acos
   hawk.math.acosh
   hawk.math.angle
   hawk.math.argmax
   hawk.math.as_pure
   hawk.math.as_vec3
   hawk.math.asin
   hawk.math.asinh
   hawk.math.atan
   hawk.math.atan2
   hawk.math.atanh
   hawk.math.cbrt
   hawk.math.ceil
   hawk.math.cho_solve
   hawk.math.chol_from
   hawk.math.cholesky
   hawk.math.clip
   hawk.math.cmul
   hawk.math.conj
   hawk.math.copysign
   hawk.math.cos
   hawk.math.cosh
   hawk.math.cross
   hawk.math.det
   hawk.math.diag
   hawk.math.diagonal
   hawk.math.dispatch
   hawk.math.dot
   hawk.math.eigh
   hawk.math.erf
   hawk.math.erfc
   hawk.math.exp
   hawk.math.exp2
   hawk.math.expm1
   hawk.math.eye
   hawk.math.fdim
   hawk.math.floating
   hawk.math.floor
   hawk.math.fma
   hawk.math.fmax
   hawk.math.fmin
   hawk.math.fmod
   hawk.math.hypot
   hawk.math.index
   hawk.math.inf
   hawk.math.int32
   hawk.math.inv
   hawk.math.isfinite
   hawk.math.isinf
   hawk.math.isnan
   hawk.math.lm_step
   hawk.math.log
   hawk.math.log10
   hawk.math.log1p
   hawk.math.log2
   hawk.math.logical_and
   hawk.math.logical_not
   hawk.math.logical_or
   hawk.math.lstsq
   hawk.math.lu_factor
   hawk.math.lu_solve
   hawk.math.mat
   hawk.math.max
   hawk.math.maximum
   hawk.math.mean
   hawk.math.min
   hawk.math.minimum
   hawk.math.mvn_sample
   hawk.math.n_samples
   hawk.math.nan
   hawk.math.norm
   hawk.math.outer
   hawk.math.pair_index
   hawk.math.pow
   hawk.math.quat_conj
   hawk.math.quat_mul
   hawk.math.quat_recip
   hawk.math.quat_rotate
   hawk.math.random
   hawk.math.ray_aabb
   hawk.math.ray_sphere
   hawk.math.ray_tri
   hawk.math.remainder
   hawk.math.rint
   hawk.math.round
   hawk.math.rsqrt
   hawk.math.sample_index
   hawk.math.sign
   hawk.math.sin
   hawk.math.sinh
   hawk.math.solve
   hawk.math.spacing
   hawk.math.split_index
   hawk.math.sqrt
   hawk.math.sum
   hawk.math.take
   hawk.math.tan
   hawk.math.tanh
   hawk.math.trace
   hawk.math.transpose
   hawk.math.tril
   hawk.math.trunc
   hawk.math.uint32
   hawk.math.vec
   hawk.math.where
```

## `hawk.plans`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.plans.Plan
```

## `hawk.runner`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.runner.GradientReport
   hawk.runner.Gradients
   hawk.runner.Runner
   hawk.runner.RunRecord
   hawk.runner.RunReport
   hawk.runner.SimResult
```

## `hawk.runtime`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.runtime.BoundPlan
   hawk.runtime.check_scatter_status
   hawk.runtime.dispatch_costs
   hawk.runtime.LoadedKernel
   hawk.runtime.PlaneStore
   hawk.runtime.steps_reverse_table
```

## `hawk.streams`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.streams.apply
   hawk.streams.in_scope
```

## `hawk.trace.flow`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.trace.flow.exec_source
   hawk.trace.flow.lift_dash_c
   hawk.trace.flow.register_source
   hawk.trace.flow.source_available
```

## `hawk`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.__version__
```

## `hawk.backends`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.backends.found
   hawk.backends.forget
   hawk.backends.refused
   hawk.backends.serving
   hawk.backends.target_id
```

## `hawk.build_settings`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.build_settings.BuildSettings
```

## `hawk.targets`

```{eval-rst}
.. autosummary::
   :toctree: generated

   hawk.targets.runs_here
```
