(perf_card_gpu-nvidia-l4)=
**NVIDIA L4** (compute capability 8.9, card of 2026-11-04).

*Run on: driver 580.178.04; CUDA runtime 12.9; host CPU Intel Xeon CPU @ 2.20GHz; compiler x86_64-conda-linux-gnu-g++ (conda-forge gcc 14.4.0-7) 14.4.0; Python 3.12.14; Warp 1.17.0, JAX 0.11.2, PyTorch 2.12.1+cu129, CuPy 14.2.0, NumPy 2.5.3.*

```{raw} html
<p class="chart-title">spread, N = 1,000,000</p>
<div class="chart" role="img" aria-label="Wall time on NVIDIA L4: hawk.simulate 2.32 s, NVIDIA Warp 4.26 s, JAX 7.24 s, CuPy 52.8 s, PyTorch with CUDA graphs 55.3 s.">
<div class="row us"><div class="who"><span class="chip" style="background:var(--mark-hawk)"></span>hawk.simulate</div><div class="track"><div class="fill" style="width:11.4%"></div><span class="val" style="left:11.4%">2.32 s</span></div></div>
<div class="row"><div class="who"><span class="chip" style="background:var(--tool-warp)"></span>NVIDIA Warp</div><div class="track"><div class="fill" style="width:26.3%"></div><span class="val" style="left:26.3%">4.26 s</span></div></div>
<div class="row"><div class="who"><span class="chip" style="background:var(--tool-jax)"></span>JAX</div><div class="track"><div class="fill" style="width:39.1%"></div><span class="val" style="left:39.1%">7.24 s</span></div></div>
<div class="row"><div class="who"><span class="chip" style="background:var(--tool-cupy)"></span>CuPy</div><div class="track"><div class="fill" style="width:87.5%"></div><span class="val" style="left:87.5%">52.8 s</span></div></div>
<div class="row"><div class="who"><span class="chip" style="background:var(--tool-pytorch)"></span>PyTorch with CUDA graphs</div><div class="track"><div class="fill" style="width:88.6%"></div><span class="val" style="left:88.6%">55.3 s</span></div></div>
</div>
<p class="axis-note">Log scale, from 1.45 s to 88.4 s.</p>
```

[Every workload, every arm and every N for NVIDIA L4](/content/performance/rk78.md)
