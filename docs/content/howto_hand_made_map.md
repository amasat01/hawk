# Bind a map you made yourself

A kernel built under `Guard(active_set=True)` reads two arrays that say which samples a launch visits: `active_map` (the sample ids) and `active_count` (a one-element `uint32`, how many map entries run). A runner makes and compacts them for you (see [Run a loop until every sample is done](howto_run_loop)). When you want a fixed set of samples stepped a fixed number of times, with no finish test, make the two arrays yourself and bind them to the launch.

```python
import numpy as np

import hawk
from hawk import Mutable, Param, Scalar, Terminated
from hawk.ext import Guard, Kind

LISTED = Kind("listed_rows", guard=Guard(active_set=True))


@hawk.kernel(kind=LISTED, steps=1)
def ramp(rate: Scalar, goal: Param, terminated: Terminated, x: Mutable[Scalar]):
    xn = x + rate
    x = xn
    terminated = xn >= goal


n = 8
arrays = {"rate": np.arange(1.0, n + 1), "goal": 1e9, "x": np.zeros(n), "terminated": np.zeros(n, dtype=bool)}
listed = np.array([6, 2, 4], dtype=np.int32)
count = np.array([3], dtype=np.uint32)

plan = hawk.deploy(ramp)
bound = plan.bind(**arrays, active_map=listed, active_count=count)
for _ in range(5):
    bound.launch()
print(arrays["x"])      # [ 0.  0. 15.  0. 25.  0. 35.  0.]
```

Only samples 6, 2 and 4 stepped, five times each; the others kept their values.

## What the arrays mean

- The map lists each sample at most once, in the order the launch runs them.
- The count is read at every launch. Writing `count[0] = 1` and launching again runs only the first listed sample; a larger count runs more of the map, up to its length.
- The map names the samples a launch visits; the finished mask still decides whether one steps. A listed sample whose `terminated` is set rests.
- A map made from a mask and the same map written by hand give the same result.

## Make the arrays from a mask

`hawk.ActiveSet(mask).arrays(plan)` returns the two arrays for a mask (set means finished), named and typed as the kernel reads them. `ActiveSet(positions=...)` states the map directly. Calling `arrays` again writes the mask as it is then into the same arrays, so a bound plan sees the change.

```python
done = np.zeros(n, dtype=bool)
done[::3] = True
fresh = {**arrays, "x": np.zeros(n)}
bound = plan.bind(**fresh, **hawk.ActiveSet(done).arrays(plan))
bound.launch()
print(fresh["x"])       # [0. 2. 3. 0. 5. 6. 0. 8.]
```

## Kernels emitted for groups of samples

A kernel declared with `compact_by=32` reads group indices, not sample ids: one map entry is 32 samples, the count is in samples, and the map is as long as the samples. A map `[1, 0, 0, ...]` with count 32 steps samples 32 to 63 and no others. `ActiveSet(mask)` compacts a mask by group for you.

Close a bound plan with `bound.close()` when you are done with it.
