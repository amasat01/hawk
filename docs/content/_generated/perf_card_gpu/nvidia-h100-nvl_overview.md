(perf_card_gpu-nvidia-h100-nvl)=
**NVIDIA H100 NVL** (compute capability 9.0, card of 2026-11-05).

*Run on: driver 560.35.03; CUDA runtime 12.9; host CPU INTEL XEON GOLD 6526Y; compiler x86_64-conda-linux-gnu-g++ (conda-forge gcc 14.4.0-7) 14.4.0; Python 3.12.14; Warp 1.17.0, JAX 0.11.2, PyTorch 2.12.1+cu126, CuPy 14.2.0, NumPy 2.5.3.*

```{raw} html
<p class="chart-title">spread, N = 10,000,000</p>
<div class="chart" role="img" aria-label="Wall time on NVIDIA H100 NVL: hawk.simulate 477 ms, NVIDIA Warp 1.11 s, PyTorch with torch.compile 8.45 s, JAX 8.81 s, CuPy 74.5 s.">
<div class="row us"><div class="who"><span class="chip" style="background:var(--mark-hawk)"></span>hawk.simulate</div><div class="track"><div class="fill" style="width:7.8%"></div><span class="val" style="left:7.8%">477 ms</span></div></div>
<div class="row"><div class="who"><span class="chip" style="background:var(--tool-warp)"></span>NVIDIA Warp</div><div class="track"><div class="fill" style="width:22.0%"></div><span class="val" style="left:22.0%">1.11 s</span></div></div>
<div class="row"><div class="who"><span class="chip" style="background:var(--tool-pytorch)"></span>PyTorch with torch.compile</div><div class="track"><div class="fill" style="width:55.8%"></div><span class="val" style="left:55.8%">8.45 s</span></div></div>
<div class="row"><div class="who"><span class="chip" style="background:var(--tool-jax)"></span>JAX</div><div class="track"><div class="fill" style="width:56.5%"></div><span class="val" style="left:56.5%">8.81 s</span></div></div>
<div class="row"><div class="who"><span class="chip" style="background:var(--tool-cupy)"></span>CuPy</div><div class="track"><div class="fill" style="width:92.2%"></div><span class="val" style="left:92.2%">74.5 s</span></div></div>
</div>
<p class="axis-note">Log scale, from 298 ms to 119 s.</p>
```

[Every workload, every arm and every N for NVIDIA H100 NVL](/content/performance/rk78.md)
