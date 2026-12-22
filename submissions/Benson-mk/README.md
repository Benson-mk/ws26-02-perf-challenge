# Benson-mk — LegacyFlow

**v15 passed all four public cases.** On a V100 PCIe ×16 with four
CPUs, the median `public_bench` score across eight fresh processes was
**0.80 ms** for v15 and **0.85 ms** for v12. The official score uses
a separate private suite.

v15 selects FP64 attention up front when a retry looks likely and
replays repeated diffusion kernels with CUDA Graphs. On three synthetic
workloads designed to trigger retries, median time fell 47–62%. Across five
general suites, times ranged from 0.46% faster to 0.18% slower.
[Matched timings and trade-offs](REVIEW.md#v15-experiments)

## How the solver works

I used `python/3.12-sci` and `cuda/12.4`. The build hook compiles a C++17
shared library for Volta (`sm_70`) with cuBLAS, OpenMP and AVX2. The
Python entry point uses `ctypes` and returns two FP64 NumPy arrays.

- **Particle energy** starts with one projection, reducing the work from
  `O(N²D²)` to `O(ND² + N²D)`. Eligible inputs use split FP16 Tensor
  Core products with FP64 score reconstruction, value pooling and
  normalization. The solver estimates pooled energy from the input scale
  and metric. It confirms low estimates against all particles and can
  select FP64 dot products immediately. The solver recomputes
  sensitive rows before depositing them. A failed range check or more
  than one eighth of the padded rows needing repair triggers a full retry.
- **Deposits** at repeated coordinates use FP64 atomic adds. With zero
  steps or a zero time increment, the CPU adds energies to a grid copy.
- **Diffusion** advances up to four steps per shared-memory patch. The
  solver keeps cell centers in FP64 and uses mixed precision for bounded
  reaction terms. Overlapping bands preserve periodic boundaries.
  For long bands the solver captures the interior four-step kernels.
  Each call loads fresh inputs and writes the final group separately.
- **Transfers** overlap computation using three CUDA streams.
  The solver packs bounded fields and uses measured bandwidth
  to select direct FP64 downloads. It reuses released pinned buffers,
  reads fresh inputs and synchronizes before returning.

## Earlier v12 public results

Each evaluation used one V100 32 GB at 150 W, four vCPUs and 8 GiB of
host memory. Each process ran one warmup and five distinct timed inputs,
including transfers and synchronization. All runs passed `smoke`,
`public_small`, `public_medium` and `public_bench`. The largest public
absolute and relative diagnostics were `1.89e-6` and `5.81e-3`. Both
outputs met the per-element tolerance `1e-6 + 1e-5 × abs(reference)`.

| V100 | PCI bus | Linux CPU and memory placement | Median public_bench |
| --- | --- | --- | ---: |
| PCIe ×16 | `0b` | 0, 4, 1, 5, NUMA 0 | 1.38 ms |
| PCIe ×4 | `0a` | 0, 16, 1, 17, NUMA 0 | 1.06 ms |
| SXM2 ×8 | `41` | 8, 24, 9, 25, NUMA 1 | 0.83 ms |
| SXM2 ×8 | `42` | 8, 9, 10, 11, NUMA 1 | 0.89 ms |

The table shows one validation process per card. The ×16 process took
2.67, 2.79, 0.69, 0.73 and 1.38 ms. Across ten fresh processes the
scores ranged from 0.68 to 0.96 ms. Three more batches of four fresh
processes during v14 testing gave v12 medians of 0.830, 0.825 and
0.820 ms. The evaluator prints each trial to 0.01 ms. The middle two
process scores can average to a half-step.
[Timing variability and output allocation](REVIEW.md#public-timing-variability)

## Reproduce the public run

I ran from the repository root in a one-GPU Slurm allocation. On this
cluster the driver exposed just the assigned card. Using its UUID also
worked when Slurm GPU 1 appeared as CUDA ordinal 0.

```bash
module load python/3.12-sci cuda/12.4
mapfile -t cards < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
if [[ "${#cards[@]}" == 1 ]]; then
    export CUDA_VISIBLE_DEVICES="${cards[0]}"
fi
python3 eval.py --solution submissions/Benson-mk/solution.py --suite public --trials 5
```

## AI usage and checks

I used OpenAI Codex for development, tuning and verification. I also
tested optimization suggestions from a Claude review. The use of CUDA
Graphs and input checks in [nooobkevin's submission](https://github.com/nooobkevin/ws26-02-perf-challenge/tree/522523f78bbb067875fe9d679ce1034fe00996ce/submissions/nooobkevin)
prompted the v15 experiments. I checked
the supplied hotspot counterexample, two shared-cell cancellation cases,
large and tied scores, extreme finite values, periodic band boundaries,
odd dimensions, long trajectories, zero steps and retained output views.
I checked two additional cancellation cases against the original scalar
solver. One puts all 1,024 particles in one cell. The other uses 1,024
distinct cells. In both, small errors in particle energy can add up at
a neighboring cell whose reference value is close to zero.
