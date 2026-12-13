# When a plan or a device is busy

A bound plan runs one launch at a time. This page says what a second caller sees, what a launch over device memory leaves running, and the two reads a host plan refuses.

## A second thread waits

Threads may share one plan. A thread that calls it while another is inside the library waits for the first to finish and then runs; it is not refused, and each launch leaves its own correct result.

```python
import threading

import numpy as np

import hawk
from hawk import HawkError, Mutable, Scalar


@hawk.kernel
def affine(x: Scalar, y: Mutable[Scalar]):
    y = 2.0 * x + 1.0


n = 1000
plan = hawk.deploy(affine)
bound = plan.bind(x=np.arange(n, dtype=np.float64), y=np.zeros(n))
want = 2.0 * np.arange(n) + 1.0

seen = []


def launch_many():
    for _ in range(20):
        bound.launch()
        seen.append(bound.planes["y"].copy())


threads = [threading.Thread(target=launch_many) for _ in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(len(seen), all(np.array_equal(s, want) for s in seen))   # 160 True
```

Eight threads launched 160 times and every launch left the closed-form values. Two threads may also call one plan over their own arrays (`plan.run(x=..., y=...)`); each waits its turn and each result is right. Planes the threads share are theirs to order: the wait serialises the launches, not what you read between them.

## A launch over device memory is queued

A launch over arrays in device memory returns once it is queued, not when it has run. `bound.wait()` or `hawk.synchronize()` returns when every queued launch has run. A host launch has run when `launch()` returns, and `wait()` then returns at once. `launch()` returns the host tiles the library ran, and `0` on a device.

## `launch(block=)`

`bound.launch(block=N)` runs one launch of a device plan with `N` threads per block in place of the plan's own, over the same samples. `N` must be a positive whole number, or the call is refused before it reaches the library. The library refuses an `N` above the most threads the plan's kernel can launch with (`bound.entry_reports()["max_threads"]`) and a plan with no block to set, by its reason. A host launch has no block; it runs in tiles the library sizes:

```python
try:
    bound.launch(block=64)
except HawkError as refusal:
    print(refusal)
```

```text
launch of unit 'affine' with a block of its own: a host launch has no block: it runs in tiles the library sizes, so there is nothing to set; the partitions it runs over are stated when the plan is made
```

The plain `bound.launch()` still runs. The values of a device launch with a block of its own equal those of the default launch; this is pinned by a device test and not run here.

## `device_capacity()`

`bound.device_capacity()` returns `(resident, wave)` for a device plan: the samples the card keeps resident at the plan's register count, and the samples one run launches at once. A host plan is refused by name; it is sized by the samples it was bound over, its partitions and the tiles one launch runs (`bound.n`, `bound.partitions`, `bound.tile_count()`):

```python
try:
    bound.device_capacity()
except HawkError as refusal:
    print(refusal)
```

```text
a host plan has no device capacity, which is a read of a device plan; a host plan is sized by the samples it was bound over, its partitions and the tiles one launch runs
```

A closed plan refuses these reads with "this plan is closed".

The number of threads a host launch uses is `hawk.host_threads()`; `hawk.set_host_threads(n)` changes it and `hawk.set_host_threads(None)` restores the library's default.
