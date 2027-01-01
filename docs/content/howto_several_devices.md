# Run on several devices

One process can drive several GPUs. The array decides where a launch runs, so working on a second device is a matter
of where you put the arrays and which stream the work is queued on.

## Put the arrays on the device

```python
import numpy as np
import hawk
from hawk import Mutable, Param, Scalar


@hawk.kernel
def step(x: Scalar, a: Param, y: Mutable[Scalar]):
    y = a * x


plan = hawk.deploy(step)                      # one plan serves every device
x0 = hawk.asarray(np.linspace(0.0, 1.0, 1_000_000), device="cuda:0")
x1 = hawk.asarray(np.linspace(1.0, 2.0, 1_000_000), device="cuda:1")
y0 = hawk.asarray(np.zeros(1_000_000), device="cuda:0")
y1 = hawk.asarray(np.zeros(1_000_000), device="cuda:1")

plan(x=x0, a=2.0, y=y0)                   # runs on device 0
plan(x=x1, a=2.0, y=y1)                   # runs on device 1
```

A device is named by its exact id (`"cuda:1"`) or by the class word of its target: `"gpu"` is the first device of the GPU target and
`"gpu:1"` the second, the same devices as `"cuda:0"` and `"cuda:1"`. Where a *target* is named (`targets=("cpu",)`, `targets=("gpu",)`),
`"cpu"` is the class word of the host and `"gpu"` of the GPU. A class word that two served targets share is refused by name.

`hawk.device_props("cuda:1")` reports the properties of one device (name, multiprocessor count, memory, the roofline
ridge), so a script can size each device's share of the work. A launch refuses arrays that live on different devices, and
names the two.

## Overlap the devices

A launch returns before the device finishes. Queue the work of each device on its own stream and wait for both at the end:

```python
with hawk.Stream(device="cuda:0") as s0:
    plan(x=x0, a=2.0, y=y0)
with hawk.Stream(device="cuda:1") as s1:
    plan(x=x1, a=2.0, y=y1)
s0.synchronize()
s1.synchronize()
```

The streams page, [Put hawk's work on your stream](howto_streams), covers events and captures.

## One host, one answer

To split one batch, slice it into one piece per device, run the pieces as above, and join the results on the host with
`hawk.to_numpy`. A reduction over the pieces is a sum of the per-device sums. The slice boundaries decide the order of the
additions, so keep them fixed if you need the same bits from run to run (see [Determinism](determinism)).
