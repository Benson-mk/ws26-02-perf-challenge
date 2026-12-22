# Benson-mk — LegacyFlow

I used `python/3.12-sci` and `cuda/12.4`. The build hook compiles a C++17
shared library for Volta (`sm_70`) with cuBLAS, OpenMP and AVX2. The
Python entry point uses `ctypes` and returns two FP64 NumPy arrays.

## Approach

- **Attention** projects the features once in FP64, reducing the cost from
  `O(N²D²)` to `O(ND² + N²D)`. For large aligned inputs with 64 to 128
  features, I use the row norm and largest component to split each value
  into three FP16 parts. A 32 × 64 tile uses eight Tensor Core products,
  keeps the leading and two mixed products separate, then reconstructs
  the scores in FP64 and computes exponentials and row sums. I measure
  the packing error and estimate how much it can affect each pooled
  energy. This estimate, magnitude and concentration checks, and the
  effective number of keys can trigger a full-precision retry.
  Other paths use FP64 dot products, including a fused 64 × 64 kernel
  and a warp or shared tile for narrow features. The grouped and Tensor
  Core kernels use a range-reduced degree-eight exponential. Pooling and
  normalization use FP64. For ill-conditioned rows I recompute competing
  scores in scalar order, allowing for multiple particles hitting one cell.
- **Deposits** use FP64 atomic additions for duplicate coordinates. With
  zero steps or a zero time increment, the host adds the energies to a
  grid copy.
- **Diffusion** advances up to four steps per shared-memory patch.
  Alternating buffers carry boundary rows from one horizontal band to
  the next. The evolving field and Laplacian stay in FP64. The compact
  path evaluates the reaction in FP32 for magnitudes up to four and
  FP64 above that.
- **Transfers** overlap with computation on three CUDA streams. The
  Tensor Core path uploads four groups of FP64 features. Bounded fields
  use FP32 or a 24-bit encoding. I measure download throughput on the
  final band and use direct FP64 transfers on fast links. A range failure
  triggers a full-precision retry. The solver reuses scratch space and
  up to two released output allocations, with a 256 MiB cap on pinned
  outputs. It reads fresh inputs and synchronizes before returning.

## Public results

I ran `eval.py --suite public --trials 5` with one V100 32 GB, four
vCPUs and 8 GiB of host memory. All four GPUs enforced 150 W. The
medians include transfers and synchronization after one warmup. Each
run passed `smoke`, `public_small`, `public_medium` and `public_bench`.

| V100 | PCI bus | Linux CPU and memory placement | Median public_bench |
| --- | --- | --- | ---: |
| PCIe ×16 | `0b` | Slurm defaults | 0.95 ms |
| PCIe ×4 | `0a` | 0, 16, 1, 17, NUMA 0 | 1.15 ms |
| SXM2 ×8 | `41` | 8, 9, 10, 11, NUMA 1 | 0.94 ms |
| SXM2 ×8 | `42` | 8, 24, 9, 25, NUMA 1 | 0.90 ms |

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
I also tested whether rounding in many particle energies can cause a
neighboring cell to exceed its tolerance after diffusion.
