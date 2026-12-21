# Benson-mk — LegacyFlow

I used `python/3.12-sci` and `cuda/12.4`. The build hook compiles a C++17
shared library for Volta (`sm_70`) with cuBLAS, OpenMP and AVX2. The
Python entry point uses `ctypes` and returns two FP64 NumPy arrays.

## Approach

- **Attention** starts with the FP64 projection `Q = (P @ M) / sqrt(D)`.
  This reduces the main calculation from `O(N²D²)` to `O(ND² + N²D)`.
  For large, aligned inputs, a CUDA kernel computes 64 × 64 tiles of
  scores, exponentials and row sums in one pass. cuBLAS pools the
  weighted features. For narrow inputs, a warp processes a single query
  or a block computes 64 queries using a shared tile of weights. The
  solver shifts by a row maximum when necessary, normalizes pooled
  features before squaring them and checks the range of compressed
  transfers. It recomputes competing scores in scalar order for sensitive rows,
  accounting for errors that can accumulate at a shared cell.
- **Deposits** use FP64 atomic additions for duplicate coordinates. With
  zero steps or a zero time increment, the host adds the energies to a
  grid copy.
- **Diffusion** advances up to four steps per shared-memory patch. Two
  alternating work arrays carry intermediate boundary rows from one
  horizontal band to the next. The state and Laplacian stay in FP64.
  The compact path evaluates the reaction in FP32 for magnitudes up
  to four and FP64 above that.
- **Transfers** overlap with computation on three CUDA streams. Bounded
  fields use FP32 or a 24-bit encoding. On faster links, selected bands
  return directly as FP64. A range failure triggers a full-precision
  retry. The solver reuses scratch space and up to two released output
  allocations, with a 256 MiB cap on pinned outputs. It reads fresh
  inputs every call and synchronizes before returning.

## Public results

I ran `eval.py --suite public --trials 5` with one V100 32 GB, four
vCPUs and 8 GiB of host memory. All four GPUs enforced 150 W. The
medians include transfers and synchronization after one warmup. Each
run passed `smoke`, `public_small`, `public_medium` and `public_bench`.

| V100 | PCI bus | Linux CPU and memory placement | Median public_bench |
| --- | --- | --- | ---: |
| PCIe ×16 | `0b` | 0, 4, 1, 5, NUMA 0 | 0.89 ms |
| PCIe ×4 | `0a` | 0, 1, 2, 3, NUMA 0 | 1.02 ms |
| SXM2 ×8 | `41` | 8, 24, 9, 25, NUMA 1 | 0.85 ms |
| SXM2 ×8 | `42` | 8, 24, 9, 25, NUMA 1 | 0.89 ms |

The largest public absolute and relative diagnostics were `1.19e-4`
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
