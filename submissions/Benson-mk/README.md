# Benson-mk — LegacyFlow

I used `python/3.12-sci` and `cuda/12.4`. The build hook compiles a C++17
shared library for Volta (`sm_70`) with cuBLAS, OpenMP and AVX2. The
Python entry point uses `ctypes` and returns two FP64 NumPy arrays.

## Approach

- **Particle energy** starts with an FP64 projection, reducing the work
  from `O(N²D²)` to `O(ND² + N²D)`. For moderately scaled inputs
  with 768–65,536 particles and 44–128 features, I split queries and keys
  into three FP16 parts per value. A 32 × 64 tile uses eight Tensor
  Core products, reconstructs the scores in FP64 and computes row
  weights and sums. I mask padded keys before any reduction. The
  value product and normalization use FP64. For panels of 48, 64, 80
  or 96 columns I can store positive weights with seven exponent bits
  and 25 fraction bits, then decode them in a split FP64 product.
  I use 128 threads per block for the two narrower panels and 256 for
  the others. With 64 columns I switch to cuBLAS above 120 blocks of
  64 padded queries. I estimate the effect of packing error on each
  energy and check magnitude, concentration and effective key count.
  I recompute sensitive rows in FP64 before depositing them. Up to
  32 blocks share the keys of each such row. If more than one eighth
  of the padded rows need correction, or a range check fails, I repeat
  the solve in FP64. Poorly conditioned rows can also require competing
  scores in the original scalar order.
- **Other widths** use FP64 dot products. A warp or a group of warps
  can keep narrow features and partial sums on chip. For groups of
  narrow queries each lane owns one row and shares keys in blocks
  of 32. Larger products use bounded tiles. The grouped and Tensor
  Core paths evaluate the exponential with range reduction and an
  FP64 polynomial.
- **Deposits** use FP64 atomic adds for repeated coordinates. With zero
  steps or zero time increment I add energies to a grid copy on the CPU.
- **Diffusion** advances up to four steps per patch. Alternating buffers
  carry boundary rows into the next band. I keep centers in FP64 and
  evaluate the compact path's reaction in FP32 up to magnitude four.
  For magnitudes above four and up to 65,536, shared-memory updates
  reduce the sine argument modulo 2π in FP64 and evaluate the sine
  and tanh tail in FP32. This can apply to long trajectories and to
  steps after the first in the final group. For short trajectories I can exchange
  neighbors and compute increments in FP32 inside cold patches.
  For long bands I load a 32 × 32 patch once for four updates and
  write its central 24 × 24 cells. I choose up to ten bands based
  on grid size and measured download speed, aligning cuts to 24 rows.
- **Transfers** use three CUDA streams. Below 2,048 particles I upload
  all feature rows at once and zero any padding on the GPU. For larger
  Tensor Core products I split uploads near 1/4, 7/16 and 11/16 of
  the rows, score earlier tiles while later ones upload and send
  coordinates after the features. I return energy during diffusion.
  On large grids two workers publish packed stripes while the caller
  submits copies and stencil kernels. Bounded fields use FP32 or a
  24-bit representation.
  The measured download rate determines how many bands can return
  directly to a pinned FP64 output. A range failure triggers a
  full-precision retry. The solver keeps up to three released output
  buffers to reuse across grid sizes. It caps pinned outputs at 256 MiB
  and can release idle buffers before retrying a failed allocation.
  Each call reads its inputs and synchronizes before returning.

## Public results

I ran `eval.py --suite public --trials 5` with one V100 32 GB, four
vCPUs and 8 GiB of host memory. All four GPUs enforced 150 W. The
medians include transfers and synchronization after one warmup. Each
run passed `smoke`, `public_small`, `public_medium` and `public_bench`.

| V100 | PCI bus | Linux CPU and memory placement | Median public_bench |
| --- | --- | --- | ---: |
| PCIe ×16 | `0b` | 0, 4, 1, 5, NUMA 0 | 1.38 ms |
| PCIe ×4 | `0a` | 0, 16, 1, 17, NUMA 0 | 1.06 ms |
| SXM2 ×8 | `41` | 8, 24, 9, 25, NUMA 1 | 0.83 ms |
| SXM2 ×8 | `42` | 8, 9, 10, 11, NUMA 1 | 0.89 ms |

On the PCIe ×16 setup, I also repeated the public benchmark in ten
fresh evaluator processes. The median of their five-trial scores was
0.82 ms. The table shows the individual four-card validation runs.

The largest public absolute and relative diagnostics were `1.89e-6`
and `5.81e-3`. Every element of both arrays passed the combined
tolerance. These timings cover the public benchmark.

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

I used OpenAI Codex for development, tuning and verification. I checked
the supplied hotspot counterexample, two shared-cell cancellation cases,
large and tied scores, extreme finite values, periodic band boundaries,
odd dimensions, long trajectories, zero steps and retained output views.
I also tested whether rounding in many particle energies can cause a
neighboring cell to exceed its tolerance after diffusion.
