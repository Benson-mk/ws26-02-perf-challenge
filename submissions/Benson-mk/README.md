# Benson-mk — LegacyFlow

**v16 passed all four public cases.** A clean build on a 150 W V100
PCIe ×4 with four vCPUs and 8 GiB of host memory gave a **1.04 ms**
median on `public_bench`. The five trials after warmup took 2.97, 2.92,
1.03, 1.03 and 1.04 ms. Both outputs met the elementwise tolerance
`1e-6 + 1e-5 × abs(reference)`.

On a V100 PCIe ×16, the median time for three synthetic workloads fell
from **27.5988 ms** with v15 to **13.8196 ms** with v16 across 24 paired
rounds. Three additional rounds with fresh inputs gave **13.9978 ms**.
The official leaderboard uses a separate private suite.
[Measurements, accuracy and trade-offs](REVIEW.md#v16-experiments)

## How the solver works

I used `python/3.12-sci` and `cuda/12.4`. The build hook compiles a C++17
shared library for Volta (`sm_70`) with cuBLAS, OpenMP and AVX2. The
Python entry point uses `ctypes` and returns two FP64 NumPy arrays.

- **Particle energy** starts with one FP64 projection. For eligible
  particle sets, the solver streams all query–key pairs through Volta
  Tensor Cores. It pools low weights as it goes and marks larger weights
  in a bitmap. A second kernel recomputes marked scores in FP64, combines
  the two sums and adds each energy to its grid cell with an FP64 atomic.
  Weak peaks and long lists trigger dense evaluation of the row.
- **Precision checks** cover feature range, key diversity, score range,
  refined weight, deposited energy and the grid near each deposit.
  Other inputs use the earlier split-product solver or FP64 attention.
  Failed range checks trigger a full retry from the original arrays.
- **Diffusion** advances eligible long trajectories eight steps at a
  time. Warps keep four-column strips in registers and exchange boundary
  rows through shared memory. Shorter or less regular runs use four-step
  patches or the FP64 path. CUDA Graphs reuse launch plans for repeated
  bands. Each call uploads fresh inputs and computes every output.
- **Transfers** overlap CPU packing, GPU computation and downloads.
  The streamed solver sends bounded features in signed fixed point.
  Measured link bandwidth guides the choice between packed grid output
  and direct FP64 downloads. The solver synchronizes before returning.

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
tested optimization suggestions from a Claude review. I studied
nooobkevin's use of graphs, input checks, selective attention refinement
and temporal blocking. I implemented and benchmarked my own variants.
[Earlier solver](https://github.com/nooobkevin/ws26-02-perf-challenge/tree/522523f78bbb067875fe9d679ce1034fe00996ce/submissions/nooobkevin) ·
[Later solver](https://github.com/nooobkevin/ws26-02-perf-challenge/tree/8569e9fdf26b12c8c9f0af84ac36cb8d72bbe5c4/submissions/nooobkevin)

I checked
the supplied hotspot counterexample, two shared-cell cancellation cases,
large and tied scores, extreme finite values, periodic band boundaries,
odd dimensions, long trajectories, zero steps and retained output views.
I checked two additional cancellation cases against the original scalar
solver. One puts all 1,024 particles in one cell. The other uses 1,024
distinct cells. In both, small errors in particle energy can add up at
a neighboring cell whose reference value is close to zero.
