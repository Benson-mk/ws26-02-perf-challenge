# LegacyFlow performance review

**v19 is the current submission.** I compared it with v18 (`6bcf2c9`)
using fresh inputs, including transfers and synchronization in each call.

[v19 experiments](#v19-experiments) ·
[v18 experiments](#v18-experiments) · [v17 experiments](#v17-experiments) ·
[v16 experiments](#v16-experiments) ·
[v15 experiments](#v15-experiments) ·
[v14 experiments](#v14-experiments) · [v13 measurements](#matched-measurements) ·
[Public timing variability](#public-timing-variability) · [v12 implementation](#v12-implementation-details)

## v19 experiments

### Three-workload checkpoint

On one 150 W Tesla V100 PCIe ×16, with four vCPUs on memory node 0
and 8 GiB of host memory, I ran two comparisons in opposite initial
orders. Each warmed all three workloads, then rotated v18, an intermediate
build and v19 for 12 rounds over three seeds. Every solver took each
position four times per run. Each entry below is a median of 24
three-call totals. All warmup and timed outputs passed.

| Synthetic suite | v18 | v19 | Time saved | Faster rounds |
| --- | ---: | ---: | ---: | ---: |
| Broad | 12.6098 ms | 10.998256 ms | 12.78% | 24/24 |
| Irregular | 14.7278 ms | 12.6989 ms | 13.78% | 23/24 |
| Earlier Primary | 10.4731 ms | 9.2928 ms | 11.27% | 24/24 |

The Broad run medians were 10.9768 and 11.0324 ms. Twelve of the 24
totals were below 11 ms. The two central totals were 10.987566 and
11.008946 ms. Their mean cleared the checkpoint by 1.744 microseconds.
The medians when v19 ran first, second and third were 11.3705, 10.9494
and 10.9646 ms. These measurements are sensitive to solver order.

With one solver per fresh Python process and Slurm placement on ×16,
each process ran one warmup and three trials with new inputs. The
median of six Broad process medians fell from 12.0474 to 11.4401 ms.
The v19 medians ranged from 10.834 to 12.172 ms. Across two processes
per solver on each additional suite, Irregular fell from 14.0629 to
13.0363 ms, Stretch from 16.0662 to 15.4489 and Varied from 13.2747
to 11.8349. Individual fields could slow down. The Stretch field
increased from 5.897 to 6.103 ms and the Irregular slab from 5.173 to
5.260 ms. The official judge uses a separate private suite.

### Attention and data movement

- One CPU worker prefetches input while the caller submits copies.
  Four reusable feature slots carry 128 rows for widths over 96 and
  256 otherwise. Two grid slots hold 49,152 cells each. Smaller slots
  reduce cache pressure and require more copy calls and completion
  events. Host unrolling and 256-bit vector preference favor the tested
  CPU. A fourth idle output buffer helps with changing shapes at the
  cost of retaining memory within the 256 MiB native output limit.
- For eligible streamed inputs, the first two blocks per 128 queries
  start scoring before the second projection finishes. Sorting keys
  separately within each range gets high scores into the running peak
  early. Two partial vectors and completion events allow overlap and
  change summation order. The score kernel uses the preceding tile's
  peak to select entries. It can mark extra keys before seeing a
  larger peak. Using each lane's local weights before the exchanged
  weights also changes the order of the light sum.
- The refinement margin depends on score spread and on whether every
  occupied site receives at least 64 particles. Tighter margins save
  high-precision work and give the light sum more influence on the
  result. Rows with weak peaks or over 4,096 selected entries use all
  keys. Wider panels read one key batch ahead and use extra registers.
  The selected pass computes dot products and pooled sums in FP64,
  reduces each exponent in FP64, and uses the hardware FP32 base-two
  exponential for the fractional part. The exponential and the light
  sum both contribute rounding error.
- With direct downloads and recycled slots, eligible long sweeps
  and localized fields at total time 6.4 through 10.56 use 128 bytes
  per 48 inputs, saving one ninth of the usual 24-bit upload. Two
  21-bit values and one 22-bit value share each 64-bit word. The
  common scale is 682,000, doubled for the third value. This increases
  input rounding and lowers the range to about ±1.5375. A value
  outside the range can force a full FP64 retry. A partial final
  group keeps the ordinary three-byte encoding.

### Diffusion and repeated sites

For eligible 96–192 step runs with `dt` from 0.04 through 0.055,
the solver first takes at least 64 ordinary steps. It checks each band
again on every graph replay. If all magnitudes are at most 10.5 and
all five-point Laplacian magnitudes at most 15, eight fitted stages
approximate each group of 16 updates. Other bands take two ordinary
eight-step sweeps. Both routes end in the same buffer. This saves
stencil work on smooth bands and adds a scan, temporary storage,
registers and graph nodes. The fit introduces approximation error.
Using six bands on a fast link can start downloads earlier but adds
halo work. A block-count estimate switches crowded grids to four.

With at most 16 densely occupied sites, a bounded background and
enough space, the solver can evolve the background while finishing
attention. A separate fit for this field starts after at least 24
ordinary steps. Each site gets a 96 × 112 region that includes all
nearby deposits and uses ordinary FP32 sweeps. The host overlays
the central 48 × 48 values. Overlapping regions include the same
deposits and the last copy wins. This requires extra workspace,
an additional transfer and host copies. Truncating the influence
of distant deposits introduces a spatial error.

For the ordinary recurrence, an exponential weight on distance gives
a check on the 24-cell overlap. At total time `t`, use
`a = asinh(24 / (0.4 t))`. The bound over four directions is
`8 (2^20 + 4) exp(t (0.05 + 0.4 (cosh(a) - 1)) - 24 a)`,
or about 4.23 × 10⁻⁹ at `t = 12`. It uses the upper reaction derivative
0.05, a nonnegative neighbor update and the deposit magnitude guard.
The fitted stages and floating-point errors require separate numerical
checks against the original recurrence.

### Verification

The seven measured build inputs passed all four public cases and
10,015 checked calls across V100 PCIe and SXM2 runs. That count includes
warmups, repeats and the screening run. The largest error used 81.20%
of the elementwise tolerance. Checks covered 3,240 stress calls, 848
terrain and cluster inputs, five comparisons to the NumPy reference,
all 48 packed tail lengths, changing coordinates, wrapping, retries,
reduced OpenMP teams and views retained across later calls.

I replaced the graph instantiation call with a memory error in one
build and the host registration call in another. Each passed another
129 calls, including graph cycling and worker lifetime checks.

## v18 experiments

### Three-workload checkpoint

I ran the same generated cases on one 150 W V100 PCIe ×16, with four
vCPUs and 8 GiB. Each run warmed all three workloads, then rotated the
solvers across 12 rounds and three seeds. I reversed the initial order
for the second run. Each entry is the median of 24 three-call totals.

| Synthetic suite | v17 | v18 | Time saved | Faster rounds |
| --- | ---: | ---: | ---: | ---: |
| Broad | 12.9154 ms | 11.8438 ms | 8.30% | 23/24 |
| Irregular | 15.1110 ms | 14.0387 ms | 7.10% | 21/24 |
| Earlier Primary | 10.6057 ms | 9.7330 ms | 8.23% | 20/24 |

The two Broad runs measured 11.8670 and 11.8305 ms. Sixteen rounds
finished below 12 ms. On PCIe ×4 the first Broad run went from
17.1625 to 16.9961 ms and the second from 16.9221 to 16.9434 ms.
The organizer scores a separate private suite.

In separate Python processes with Slurm placement on ×16, each solver
ran one warmup and three fresh trials per workload. The median of six
Broad process medians fell from 12.2235 to 11.9302 ms. The large field
alone rose from 5.037 to 5.156 ms, while the wide attention call fell
from 3.682 to 3.385 ms. Timings depend on placement and solver order.

### Repeated features

New tests exposed a weakness in v17. Repeated keys can make rounding
errors in the light weights accumulate in the same direction. The
CPU sample missed clusters in 29 of 400 terrain cases and 31 of 448
cases varying the group size, number of groups and noise. A separate
NumPy comparison reproduced four failures on five selected inputs.

While expanding features, v18 sums columns 32 apart and collects
the signs with a warp ballot. It counts two 14-bit subsets of those
signs across all rows. A bucket reaching 16 rows triggers a full
retry from the original arrays. Exact repeats share both signatures.
The test is a heuristic for near repeats. Unrelated rows can collide
and trigger an expensive retry. The two histograms share storage with
the second partial result, adding a clear and two atomic adds per row.

### Verification

The v18 build passed all four public cases and 8,273 full solver calls
including warmups and repeats. The peak error used 69.60% of the
elementwise tolerance. All 848 terrain and cluster cases passed, as did
the five independent NumPy comparisons. Tests covered odd widths,
partial transfers, changing inputs, dense sites, cancellation, periodic
boundaries, graph reuse and retained output views. Simulating graph
allocation and staging registration failures added 129 passing calls
per build, including reduced OpenMP teams.

### Transfers and Tensor Cores

- Two workers convert 256 feature rows at a time into four cached
  slots, prefetching two input cache lines 96 doubles ahead. The
  smaller working set adds DMA calls and event waits. Performance
  depends on the CPU and memory placement. Up to four FP64 projections
  start as their inputs arrive.
- Feature and grid uploads reuse the same four events on one stream.
  Their host regions are disjoint. The caller releases a slot after
  the preceding copy completes and signals both queues on exit.
  A single-thread team uses linear storage and larger feature slices.
- The prefetched Tensor Core loop alternates two shared key tiles.
  One barrier per tile suffices because the next write targets the
  other buffer. With eight warps and 128 features, half the leading
  query vectors move to registers to keep shared storage within 48 KiB.
  In a profile the wide kernel used 245 registers per thread, up from
  235. Its time fell from 1.397 to 1.351 ms. The 96-wide panel rose
  from 1.651 to 1.671 ms.

## v17 experiments

### Three-workload checkpoint

I repeated the v16 synthetic suites below on the same V100 PCIe ×16
with four vCPUs and 8 GiB. Each run warmed all three workloads and
rotated solvers across 12 rounds with three seeds. I reversed the
initial order for the second run. Each entry is the median of 24
three-call totals including transfers and synchronization.

| Synthetic suite | v16 | v17 | Time saved | Faster rounds |
| --- | ---: | ---: | ---: | ---: |
| Broad | 14.4786 ms | 12.9541 ms | 10.53% | 23/24 |
| Irregular | 15.8429 ms | 14.8418 ms | 6.32% | 22/24 |
| Earlier Primary | 11.2417 ms | 10.2932 ms | 8.44% | 20/24 |

The Broad medians were 12.7760 and 13.0256 ms. Thirteen rounds took
under 13 ms. These measurements compare implementations on generated
inputs. Only the organizers can score the private suite.

### Verification

The submitted build passed all four public cases and 7,042 checked
solver calls on V100, including warmups and repeats. The largest
elementwise error used 69.60% of the allowed tolerance. The runs
covered dense deposits, cancellation, outliers, retained NumPy views,
graph replay and eviction, and retries with one to three OpenMP workers.
Two builds with simulated graph allocation or staging registration
failures passed another 258 calls through the fallback paths.

### Implementation and trade-offs

- Two CPU workers convert features and grid cells while the calling
  thread submits work. The streamed path uploads up to eight row
  slices, starting an FP64 projection after each pair. The extra
  events and cuBLAS calls allow overlap with the next upload. A
  smaller OpenMP team can also run the pipeline.
- On Linux with two allowed memory nodes and the default policy, a
  private staging allocation can prefer the other memory controller
  to spread traffic. Registration and first touch add setup time.
  With an explicit policy or failed placement, CUDA supplies pinned
  storage. On fast links with direct output, four 65,536-cell upload
  slots limit the active CPU working set to 768 KiB. Each additional
  handshake prevents the CPU from overwriting an unfinished upload.
- Within each group of 64 keys, a warp ranks squared norms and breaks
  ties by original index. Visiting the largest keys early tightens
  the running score cutoff and reduces FP64 work. Sorting costs an
  extra pass over norms and changes which contributions are rounded.
  Query order and deposit coordinates stay paired. Every key contributes.
- A new shared-memory layout reduces bank conflicts. For wide panels
  with more than a wave of 128-query blocks on 80 V100 SMs, each
  block takes a consecutive range of 32-key tiles. A query split
  between blocks needs an extra partial vector and a reduction.
  Narrower panels can use fewer warps to improve occupancy.
- The refinement margin grows for lower score variance and larger
  particle counts. This costs more FP64 products on some irregular
  inputs. It protects cells where a deposit and a negative background
  nearly cancel. The guards are empirical. The full retry remains
  available for range violations and inconsistent row statistics.
- In the FP64 fallback a rare high-norm key can make a global error
  estimate too pessimistic. The solver stores squared key norms and
  tests their softmax-weighted mean. If the estimated error of score j
  is at most `slope * norm(P[j])`, the first-order error of the
  weighted numerator scales with `slope * E[norm(P[j])²]`. A margin
  covers normalization and pooling, with a separate cap on the largest
  score perturbation. An inconclusive estimate keeps scalar refinement.
- The diffusion kernel limits register use to allow four resident
  blocks. Five bands on longer sweeps start downloads earlier at the
  cost of repeated halo work. The eight-step update and the spatial
  overlap bound are described in the v16 section.

## v16 experiments

### Matched three-workload timings

Each round adds the wall times of three complete calls to `solve`. Each
table entry is the median of those sums. Jobs 4342, 4346 and 4351 used
one 150 W V100 PCIe ×16, CPUs 0, 4, 1, 5 and 8 GiB of host memory.
These are synthetic suites. Only the organizers run the private suite.

| Suite | Paired rounds | v15 | v16 | Time saved |
| --- | ---: | ---: | ---: | ---: |
| Broad | 24 | 27.5988 ms | 13.8196 ms | 49.93% |
| Irregular | 24 | 30.0189 ms | 15.4777 ms | 48.44% |
| Earlier Primary | 24 | 14.5120 ms | 10.8219 ms | 25.43% |
| Broad, fresh seeds | 3 | 27.5561 ms | 13.9978 ms | 49.20% |
| New shapes, fresh seeds | 3 | 28.9814 ms | 13.5211 ms | 53.35% |

The broad suite uses 10,240 particles × 128 features on a 512 × 512
grid for 10 steps, 1,024 × 32 on 2,048 × 2,048 for 160 steps, and
8,192 × 64 on 1,511 × 1,523 for 80 steps with repeated deposits.
Time increments are 0.05, 0.05 and 0.08. Irregular cases vary all
three shapes, including a 12,179 × 96 particle matrix. The last row
uses new inputs with 116, 48 and 70 features.

Each 12-round job warmed up, cycled three distinct seeds and varied
solver order. The initial order reversed between jobs and the number
of other variants changed. The two broad medians were **13.7238** and
**14.4723 ms**. v16 beat v15 in all 24 pairs and took under 14 ms in
14 of them. In job 4351 each timed round used a new seed after a
separate warmup. Its broad per-workload medians fell from 10.0227,
10.1770 and 7.3564 ms to 3.8625, 5.8835 and 4.2518 ms. The total
comes from matched rounds so it can differ from their sum.

### Correctness and repeatability

The timed build (`savemix`) and the clean build (`v16`) have identical
SHA-256 digests for all seven build inputs. Job 4356 built from a
clean directory and passed the four public cases. The largest public
absolute and relative diagnostics were 1.89e-6 and 5.81e-3. Each
element must satisfy `abs(error) <= 1e-6 + 1e-5 * abs(reference)`.

All **5,321** recorded v16 solves passed. The largest fraction of the
tolerance used by either output was **69.60%**. The count includes
warmups and repetitions. It covers the following runs.

| Jobs | Calls | Coverage |
| --- | ---: | --- |
| 4341, 4342, 4346, 4351 | 258 | Profiles, matched timings and fresh inputs |
| 4344 | 784 | Seeds, large deposits, mixed scales and long trajectories |
| 4345 | 558 | Cancellation, isolated sites, repeated keys and negative pockets |
| 4348 | 415 | Quantization, feature range and precision boundaries |
| 4350 | 3,240 | Earlier stress suites, adversarial inputs and unseen shapes |
| 4353 | 66 | Dispatch thresholds, changed inputs, graph replay and eviction |

The timing harness regenerated inputs, checked input hashes and
compared both outputs with an independent FP64 NumPy implementation.
For larger stress sweeps I used a full-precision GPU solver and
cross-checked it on seven cases against NumPy. I also checked retained
views, empty inputs and 66 extra calls with graph instantiation forced
to return an allocation error. Correctness jobs used PCIe and SXM2
cards. CPU placement, thread counts in child processes and link widths
can affect timings. The cluster lacked `compute-sanitizer`, so the
evidence for the memory paths comes from complete calls, including
unaligned dimensions and output lifetime checks.

### Attention decisions

- v15 materialized weights, reconstructed scores from eight Tensor Core
  products and pooled in FP64. For eligible distributions v16 pools the
  light contributions during the score pass and saves one bit per pair
  for FP64 refinement. A bitmap and a second pass cost memory and
  gather work. They avoid writing and rereading the full weight matrix.
  Both passes include every real key exactly once in the final sum.
- For a component x, take h = half(x), r = x − h and a = 1/8. Encode
  (h, half(a x + r/a)). Before rounding the second components the two
  products sum to (1 + a²)xy + (1 + a⁻²)rₓrᵧ. Scaling the query by
  log₂(e)/(1 + a²) cancels the leading factor. The remaining half
  rounding and FP32 accumulation are approximate. Two products reduced
  one wide score kernel from 1.615 to 1.496 ms against three products,
  while peak tolerance use on Broad rose from 19.32% to 48.30%.
  Single-product and more aggressive weight variants lost accuracy.
  A second value product increased register pressure or error in this
  screen, so the light tail uses FP16 operands and FP32 sums.
- AVX2 packs features in signed units of 2⁻²⁸ across up to six slices.
  This halves transfer volume relative to doubles at the cost of CPU
  work and rounding up to 2⁻²⁹ within range. The fixed-point version
  improved precision over FP32 uploads at equal size. An out-of-range
  value or conversion sentinel triggers a retry. The FP64 projection
  and selected dot products use these quantized inputs.
- Four warps share a 32-key tile. Saving query residuals in registers
  and prefetching keys reduced a wide kernel from 1.85 to 1.62 ms.
  For 96-column panels beyond two waves of blocks this increased time
  from 2.52 to 3.78 ms, so that path loads residuals on demand.
  A single shared tile saves space at the cost of a barrier. Interleaved
  masks, vector loads and groups of 8 or 16 lanes improve the gather
  at the cost of layout-specific code and zero padding. Rows with a weak
  peak or more than 4,096 marked pairs evaluate every key in FP64.
- Sampling 128 key pairs and 256 groups of grid cells limits CPU work
  but can miss atypical distributions. GPU checks include row norms,
  score peaks, refined mass, energy range and the mean of a 5 × 6
  neighborhood around every deposit. I added the local checks after
  an earlier candidate failed 9 of 280 negative-pocket cases and 49 of
  84 isolated-site cases. Unfavorable inputs pay for additional work
  or a full retry. The guards are empirical and cannot certify every
  possible input.
- The cutoff follows the running peak with a spread estimate to avoid
  overfilling the first tile. A gap of 11.55 in log₂ units spends more
  precision on intermediate weights than faster, less accurate settings.
  A gap of 9.95 saves work only after checking that at most 16 sites each
  receive at least 64 particles, with time increment at least 0.02 and
  total time at least 3. Exact site counting costs a host pass for
  concentrated inputs. Short horizons and coherent keys keep the more
  conservative paths. Raising the gap to 13.5 for all cases was slower.
- Fusing the energy calculation and deposit saves a temporary matrix
  and a launch. FP64 atomic ordering may vary between runs. The full
  retry recomputes from the original arrays, so an invalid fast result
  can cost two evaluations.

### Diffusion and transfer decisions

- Raising the total-time cutoff alone moved an early broad median from
  27.64 to 25.69 ms. The larger improvement came from advancing eight
  steps per 128 × 64 tile in registers, keeping 112 × 48 useful cells.
  Tiles repeat halo work and consume more registers. FP32 state and
  approximate sine, exponential and reciprocal operations save arithmetic
  and memory traffic at the cost of rounding. Higher-precision tiles and
  rational reaction fits cost more in the measured configurations.
  The sweep is limited to 48–192 steps with total time at most 12,
  time increment from 1/64 through 1/4, width at least 128, height at
  least five times the step count and at least 131,072 cells. Larger
  deposits than 2²⁰ trigger a full retry.
- Rounding the working pitch to four cells costs up to three spare
  cells per row. It enabled vector accesses and reduced an irregular
  kernel from 5.07 to 4.20 ms. An early build faulted on a misaligned
  scratch base. The final allocation pads the base as well. Graph
  replay reuses only the launch plan, with the storage and eviction
  costs described in the v15 section.
- A 24-row overlap reduces redundant computation at the expense of a
  small truncation error bounded below. Four bands work well on fast
  links. Six bands and a smaller initial upload hide more transfer
  time on slow links, at the cost of more launches. Shorter bands,
  alternate traversal orders and starting the projection or attention
  before the full particle upload gave small or inconsistent gains.
- Direct FP64 downloads into pinned outputs avoid CPU expansion on fast
  links. Slower links can benefit from packed output despite conversion
  cost and quantization. Registered raw inputs, extra CPU producers,
  cached stores, manual prefetch, write-combined staging and alternative
  output formats gave little benefit or regressed on one link. In job
  4270, three earlier transfer variants with the same broad grids,
  eight particles, four features and one update still took 9.37–9.79 ms.
  The control includes packing, computation, transfers and synchronization.
  It measures those implementations on these synthetic grids.

### Influence of the 24-row overlap

In exact arithmetic the update is monotone for the supported time
increments. Its central derivative is at most 1 − 0.75 dt, since the
reaction derivative is at most 0.05. Each neighbor contributes 0.2 dt.
After summing horizontal directions, the influence in the vertical
direction is bounded by a symmetric walk with unnormalized weights
0.2 dt, 1 − 0.35 dt and 0.2 dt. The total weight is 1 + 0.05 dt.
A path from a kept cell must travel at least 25 rows to use any value
outside the overlap. This also covers edge replication at each group
of eight steps, by stopping at the first exit.

The initial values lie between −2 and 2²⁰ + 2. These constants bound
later values by monotonicity and the direction of the reaction at
both extremes. Reflection for the normalized symmetric walk, a
two-sided exponential tail bound and `1 + x <= exp(x)` give an
absolute contribution from paths reaching either edge of at most

```text
4 × (2²⁰ + 4) × exp(12 × (0.05 + 0.4 × (cosh(t) − 1)) − 25 t)
    <= 2.053 × 10⁻¹⁰    for t = asinh(25 / 4.8).
```

This bounds the spatial truncation alone. The accuracy checks also
measure floating-point, quantization and attention errors.

## v15 experiments

The [v13 input estimate](#what-changed-in-v13) helps when the solver would
otherwise compute attention twice. It scans 128 sample rows, then checks
the entire particle matrix only for low estimates. That extra read helps
when the sample is unrepresentative. Correlated inputs can still cause
the estimate to select a slower kernel. The FP64 and Tensor Core paths
each apply their own numerical checks.

On eligible long bands, the solver records the interior four-step
kernels, leaving input copies, deposits, the final group of one to four
updates and output transfers outside the graph. The key includes both
device addresses, the band's start and height, width, step count and
time increment. Workspace growth clears all graphs. Each calling thread
keeps up to 30, evicting the oldest first. Repeated shapes save launches
at the cost of graph setup and storage. If instantiation runs out of
memory the solver launches the same kernels directly.

### Matched V100 PCIe results

Jobs 4060 and 4063 ran on the same 150 W V100 PCIe ×16 with CPUs
0, 4, 1, 5 and 8 GiB of host memory. I rotated solver order within each
job and reversed the starting order between jobs. Input hashes matched.
Each [general suite](#matched-measurements) sums three complete calls
to `solve` per round, including transfers and synchronization. Each
scaled case times one call. The rounds cycle three seeds after warmup.
The table compares medians across both runs. A win means a shorter
wall time on the same input.

| Workload | v12 ms | v15 ms | Time change | v15 wins |
| --- | ---: | ---: | ---: | ---: |
| Primary | 14.8483 | 14.8406 | −0.05% | 32/64 |
| Larger | 17.9131 | 17.9458 | +0.18% | 34/64 |
| Primary, new seeds | 14.7895 | 14.7466 | −0.29% | 33/64 |
| Larger, new seeds | 17.8482 | 17.7661 | −0.46% | 33/64 |
| Irregular dimensions | 13.3567 | 13.3519 | −0.04% | 34/64 |
| 1024 × 64, P × 0.8 | 1.5838 | 0.7364 | −53.51% | 24/24 |
| 6144 × 64, P × 0.8 | 10.2290 | 3.8593 | −62.27% | 24/24 |
| 8192 × 96, P × 0.7 | 13.4689 | 7.1464 | −46.94% | 24/24 |

The last three distributions deliberately provoke retries. Their
frequency in the private suite is unknown. General workloads showed
small changes relative to run-to-run variation. For example, the
100-step diffusion call took 1.22% less time, while the irregular
83-step diffusion call took 0.95% more. On PCIe ×4 (4062), all five
general medians improved by 0.10–1.17% across 32 pairs per suite.

### Public results and verification

I rebuilt both solvers and alternated eight fresh evaluator processes
per version on each PCIe card. Each process ran one warmup and five
timed trials. All four public cases passed. The ×16 scores ranged from
0.68 to 0.94 ms for v12 and 0.70 to 1.01 ms for v15.

| Public benchmark, four CPUs | v12 median ms | v15 median ms |
| --- | ---: | ---: |
| PCIe ×16 (4070) | 0.850 | 0.800 |
| PCIe ×4 (4069) | 1.115 | 1.100 |

The earlier ×16 public subprocesses inherited a single OpenMP CPU
place and gave medians of 0.820 and 0.835 ms respectively. The main
paired harness ran with all four CPU places. Jobs 4069 and 4070 also
regenerated and checked the input hashes for the five suites.

- On PCIe ×4 (4058), v15 passed 2,580 stress solves and another 660
  calls across 132 conditions, including warmups and repeats. The peak
  error used 38.38% of the per-element tolerance in that run. All 11
  retained views and both empty inputs passed.
- All 540 calls per version passed in each of 4060, 4062 and 4063.
  The maximum tolerance usage across these jobs was 38.49%.
- On SXM2 (4059), 24 calls varied inputs, shapes, time increments and
  step counts, including partial final groups and FP64 retries. Five
  retained views stayed intact. The clean public build scored 0.93 ms.
  A build forcing a graph instantiation allocation failure (4061)
  also passed the 24 calls, retained views and public suite.
- Job 4071 used a fixed workspace and 12 distinct time increments.
  At least four bands per increment exceeded the 30-entry cache.
  All 16 calls passed, including revisits to the first and last
  increments with new input data. The first output stayed intact.

### Candidate comparisons

I tested the ideas from the [first-place implementation](https://github.com/nooobkevin/ws26-02-perf-challenge/tree/522523f78bbb067875fe9d679ce1034fe00996ce/submissions/nooobkevin)
against our own solver. The following measurements concern experimental
builds. All percentages compare medians within a job.

- Graph replay alone reduced Primary time by 1.26% on PCIe ×4 (4044)
  and 0.25% on ×16 (4046). Allocating a spare pinned grid saved 0.20%
  on warmed Primary at the cost of extra locked host memory. Its ×16
  warmup took 265 ms versus 60 ms for v12. The spare variant ran first,
  so that comparison includes CUDA startup. I kept on-demand allocation.
- Two rational fits to the reaction term passed 2,580 cases each
  (4045). Adding the shorter fit to the selector and graphs improved
  Primary by 0.23% versus v12 but slowed Larger by 0.40% (4056).
  Changes to band sizing also gave mixed results. I kept v12's
  reaction calculation and bandwidth-based band selection.
- I tried dropping one or two of the eight Tensor Core products and
  charging the omitted terms against the row error estimate. The
  stricter checks made the two variants 53% and 104% slower on Primary
  (4053, SXM2). Grouping adjacent rows in registers and packing cold
  intermediate cells also cost 0.77–1.35% in that screening run.
  The solver retains FP64 pooling, deposits and cell centers. The
  [earlier precision experiments](#v14-experiments) explain the
  cancellation and drift risks of reducing precision further.

## v14 experiments

I compared 20 variants with the same v12 library used in job 3820.
The target was a repeatable 3–5% reduction on Primary, with both outputs
within tolerance and no material regression on other suites. Timing used
one V100 PCIe 32 GB at Gen3 ×16, bus `0b`, 150 W, with four Threadripper
1950X cores (Linux 0, 4, 1, 5), NUMA 0 and 8 GiB of host memory.

Each comparison used 32 paired rounds after a separate warmup. I rotated
the order and cycled three input sets, summing three full Python calls
per round before taking the median. This includes allocation, host work,
copies, kernels, repairs, retries and synchronization. All 60 four-array
input hashes matched job 3820 across the five [synthetic suites](#matched-measurements),
including warmups. Each percentage compares medians within one job.
Negative values mean less time.

### Precision and performance

The table shows selected variants. The last column counts failed case
labels once across the stress groups run for each variant. Repeat timings,
public evaluations and profiling are separate.

| Job | Variant | v12 Primary ms | Variant ms | Time change | Wins | Failed / tested |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3919 | FP32 subtotals of 16 keys | 14.5198 | 13.2271 | −8.90% | 32/32 | 172 / 2,580 |
| 3923 | One 8-key subtotal at a time | 14.3969 | 13.3506 | −7.27% | 32/32 | 243 / 2,580 |
| 3923 | One 4-key subtotal at a time | 14.3969 | 13.6196 | −5.40% | 32/32 | 134 / 2,580 |
| 3955 | Sampled similarity check, 8 keys | 14.4215 | 13.6976 | −5.02% | 31/32 | 227 / 2,580 |
| 3930 | 32 × 64 patch, five updates | 14.4251 | 14.6229 | +1.37% | 8/32 | 0 / 1,328 |
| 3930 | Warp shuffle, four updates | 14.4251 | 14.7593 | +2.32% | 5/32 | 0 / 1,328 |
| 3943 | FP32 local sum of squared weights | 14.4954 | 14.4026 | −0.64% | 21/32 | 0 / 2,220 |

The original 1,328 stress cases included `coherent-29` and `coherent-53`.
I added 382 deposit and threshold cases, 510 alignment and score cases,
and 360 cases varying the angle between adjacent feature rows. I ran
all four groups for pooling, the first three for score changes and the
original group for stencil changes. These deliberately difficult inputs
measure failure modes. Their frequencies depend on the test design.

### Why short FP32 subtotals failed

Each subtotal uses FP32 operands and fused multiply-adds, then contributes
to an FP64 total. Keeping one subtotal live reduced register spills. The
four-key version passed all 1,328 original cases, then failed 12 alignment
cases and 122 angle cases. Two legal one-step inputs illustrate how a
small energy error can exceed the grid tolerance after diffusion.

- **One deposit cell.** In `aligned-5.0-128-1-256-1.97`, all 1,024 particles
  write to the same cell. Its neighbor ends near zero. Against the scalar
  reference, the four-key energy used 9.72% of its tolerance and the grid
  used 191.50% in all three runs. The v12 and guarded results used at most
  7.60% on this input (job 3941).
- **Distinct cells.** In `angled-5.0-128-4-0-1`, four neighbors contribute
  to a near-zero cell. All 1,024 coordinates are distinct. Adjacent feature
  pairs have cosine similarity near 0.613, below the 0.7 cutoff. The
  four-key variant still used 116.00% of the grid tolerance. I bounded the
  error using the recorded GPU comparison and a separate scalar replay
  of the same input. The two four-key similarity checks each failed 25 of
  the 120 angle cases with entirely distinct coordinates.

### Guarded pooling

The conservative versions track deposit concentration and limit mixed
precision to eligible inputs with at most eight writes per hash bucket.
For diffusion they also require an initial field minimum of at least
−0.05 and `steps × dt ≤ 1.5`. A row check allows for operand conversion,
subtotal rounding, packed weights and propagation. These checks can
require an extra scan of the grid or send work back to FP64.

| Job | v12 Primary ms | Guarded 4-key ms | Change | Guarded 8-key ms | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3923 | 14.3969 | 14.4217 | +0.17% | 14.4463 | +0.34% |
| 3970 | 14.4806 | 14.4970 | +0.11% | 14.5015 | +0.14% |
| 3983 | 14.5996 | 14.6066 | +0.05% | 14.5478 | −0.36% |

Across 96 Primary pairs, the four-key guard won 44 and the eight-key
guard won 49. Each guard passed 4,230 recorded solves including warmups,
repeats and 660 calls across 132 additional conditions. Peak tolerance
usage was 38.38%. Both passed all four public cases in eight fresh
processes each. Slurm marked jobs 3970 and 3983 failed when profiler
startup failed **after** timing and public checks completed. Job 3988
captured the trace separately.

For a separate single-solve experiment I replaced the attention input's
grid with its absolute value and recomputed the reference. The eight-key
guard saved 9.13–9.30% and won 95/96 pairs. Keeping v12's pooling kernel
gives up this gain on nonnegative fields and avoids maintaining two
pooling kernels.

### GPU profile

Job 3988 recorded 39 post-warmup ranges. These are kernel times from
three inputs per configuration. The paired wall times above determine
the version choice.

- **Pooling.** On the attention input, `pool_values` fell from 2.4103 ms
  in v12 to 1.8776 and 1.6000 ms with four- and eight-key subtotals.
  The conservative four-key version chose FP64 on all three ordinary
  inputs and took 2.4114 ms.
- **Diffusion.** The five-step patch cut main launches from 184 to 152.
  Registers allocated per block doubled from 12,288 to 24,576. CUDA's
  occupancy model gave a ceiling of 50%, down from 62.5% (jobs 3990
  and 3991). Patch and tail kernels together rose from 4.1318 to 4.4582 ms.
- **Scores.** FP32 cross-term reconstruction triggered a full retry on
  all three traced inputs. The squared-weight change was 0.06% slower
  on new Primary seeds and 1.62% slower on Larger.

### Replaying the evidence

Open `LegacyFlow-review.html` in the separate human-review bundle.
The v14 tab filters results by workload and stress-test outcome. Export
the selected rows as CSV to compare job IDs with the underlying logs.
From `records/LegacyFlow-v14-trials/`
run `shasum -a 256 -c files.sha256` and `python3 -B audit.py` with NumPy.
The audit recomputes the timing and error tables from 74,806 logged calls
across all builds, including failed candidates, warmups and repetitions.
The experiment README gives the Slurm commands and scalar replay.
Input regeneration matched on x86-64 with NumPy 2.5.5. The first
warmup hash differed on arm64 with NumPy 2.5.1.

## What changed in v13

The v13 candidate reduced time by 47–63% on three inputs chosen to
provoke full retries. On five general suites its change ranged from
−0.30% to +1.12%. The extra selection logic also cost up to 15.80%
on fields outside the compact transfer range.

The baseline is v12 at `24cc6fa`. The experimental build labelled
`verified` in the measurements adds one decision before the Tensor Core
path. It samples 128 rows of the particle matrix P. For roughly isotropic,
zero-mean features of variance v, it estimates pooled energy as
`v³ × ||M||²_F / D`, where D is the feature count and M is the metric.
An estimate below 5 prompts a full pass over P to account for the mean
vector and centered variance. If the estimate stays low, the solver
selects the existing FP64 attention path directly. Both versions use
the same diffusion and transfer code.

The threshold gives some room above v12's repair floor of 4. The estimate
can save an expensive retry, at the cost of extra reads and sensitivity
to the feature distribution. Both paths keep their own accuracy checks.
The [current kernel](kernel.cu) uses this selector in v15.

## Matched measurements

Job 3820 used a Threadripper 1950X on four physical cores (Linux
0, 4, 1, 5), NUMA node 0 and one V100 PCIe 32 GB at Gen3 ×16, bus
`0b`, 150 W. The host allocation was 8 GiB. I rotated execution order
on matched inputs. Each wall time covers the Python call, host work,
copies, kernels, repairs, retries and synchronization.

| Workload | v12 ms | v13 ms | Time change | v13 wins |
| --- | ---: | ---: | ---: | ---: |
| Public benchmark | 0.8200 | 0.8200 | 0.00% | 1/4 |
| Primary | 14.5200 | 14.5388 | +0.13% | 7/16 |
| Larger | 17.4706 | 17.4777 | +0.04% | 8/16 |
| Primary, new seeds | 14.4438 | 14.5501 | +0.74% | 6/16 |
| Larger, new seeds | 17.5028 | 17.4497 | −0.30% | 9/16 |
| Irregular dimensions | 13.0139 | 13.1602 | +1.12% | 6/16 |
| 1024 × 64, P × 0.8 | 1.5302 | 0.6067 | −60.35% | 12/12 |
| 6144 × 64, P × 0.8 | 10.1230 | 3.7909 | −62.55% | 12/12 |
| 8192 × 96, P × 0.7 | 13.5414 | 7.1591 | −47.13% | 12/12 |

Time change is `100 × (median(v13) / median(v12) − 1)`. A negative value
means less time. A win requires a strictly shorter paired time. The public
row compares four process scores, each the median of five trials rounded
by the evaluator. The scaled rows each use three input seeds four times.

For the five synthetic suites I added three complete solves within each
round, then took the median across 16 rounds. Each suite cycles three
input sets after a separate warmup. Repetition measures runtime variation.
The first three Primary rounds gave 14.4335 ms for v12 and 14.8630 ms for
v13 (+2.98%). With the new seeds, the first three gave 14.6963 and
14.4772 ms (−1.49%). A short run can change the direction of the comparison.

| Suite | Attention | Diffusion | Repeated writes |
| --- | --- | --- | --- |
| Primary | 8192 × 96, 512², 12 steps | 512 × 32, 2048², 96 | 6144 × 64, 1024², 48 |
| Larger | 8192 × 128, 512², 12 | 512 × 32, 2048², 100 | 16384 × 16, 1024², 48 |
| Irregular | 7333 × 89, 411 × 481, 17 | 769 × 31, 1931 × 1999, 83 | 10241 × 15, 991 × 1003, 59 |

Each cell lists particles × features, grid size and step count.

## Where the selector helps and hurts

I took the median of four pairs per condition. These cases also informed
the design, so the last pass measures regressions on known inputs.

| Conditions | v13 faster | Over 10% faster | Over 10% slower | Largest slowdown |
| --- | ---: | ---: | ---: | ---: |
| 36 scale and shape combinations | 34 | 18 | 0 | 1.43% |
| 12 deliberately skewed distributions | 8 | 6 | 0 | 4.77% |
| 84 controlled repair cases | 64 | 59 | 4 | 15.80% |

With 4107 particles and 87 features, sampling alone cost 27.53% when
the sampled rows were unusually small and 28.70% with a shared feature
offset. Checking the full matrix reduced those penalties to 4.77% and
4.09%. All four large repair-case slowdowns involved a grid cell at
−2.25, which forces a retry after attention. Checking the grid earlier
reduced the worst slowdown in that group to 4.51%. This extra step
reduced overlap between packing and GPU work. On the skewed inputs,
the worst slowdown rose to 15.82%.

## Accuracy

The evaluator requires finite FP64 grid and energy arrays. For each
element the error budget is `1e-6 + 1e-5 × abs(reference)`. Reported
usage is the largest absolute error divided by its own element's budget,
taken over both arrays. A value of 100% is the limit. The large
comparisons used independent FP64 NumPy calculations, grouping repeated
rows or exploiting periodicity where applicable. The scalar reference
also checked the cancellation case described below.

- Job 3819 used the ×4 PCIe card for correctness. Both versions passed
  1,328 stress solves, 11 retained-view checks and two empty cases each.
  The peak among the 1,328 was 38.38% for each version. The cases include
  256 concentrated deposits and 40 long trajectories. The 512-step
  probes extend beyond the 30-step limit for student counterexamples.
- Job 3820 checked 960 solves per version on ×16, including warmups
  and repeats. Peak usage was 10.68%. Each of the four fresh evaluator
  processes per version also passed all four public cases.

## Earlier V100 experiments

Job 3783 measured each change separately against a v12 Primary median
of 14.6468 ms over 20 pairs on PCIe ×16. The percentages use that
job's baseline. Additional stress runs checked the faster variants.

| Experiment | Primary time change | Reason to keep the v12 path |
| --- | ---: | --- |
| Store FP32 fields between diffusion passes | −1.406% | 26 of 40 long trajectories exceeded tolerance at 512 steps. |
| Accumulate 16 keys at a time in FP32 | −8.595% | Two legal counterexamples failed after concentrated deposits. |
| Compile with `-ftz=true` | +0.661% | Primary and Larger both slowed on new seeds. |
| Return the first 25%, 50% or 75% of bands in 24 bits | +2.498% to +8.990% | Packing and decoding added work on the fast link. |
| Expand patches from 32 × 32 to 64 × 64 | +7.405% | More cells per patch produced output, but diffusion took 17.57% longer. |

In `coherent-53`, 1,024 particles deposit into one cell. Rounding
accumulates before diffusion nearly cancels the adjacent cell. The
original scalar reference confirmed 106.89% usage for FP32 subtotals.
Both v12 and the v13 candidate used 17.34% on this case. Protecting
large weights in FP64 fixed the subtotal experiment but increased
Primary time by 41% or 121%, depending on the threshold.

Extending the repair limit can avoid a full solve on small matrices.
For 16,384 particles, 64 features and 8,192 sensitive rows, a blanket
50% limit increased time from 36.974 to 81.971 ms. v12 retains 12.5%.

## Public timing variability

The [public runs](README.md#public-results) used the same v12 sources
in separately compiled libraries. Job 3716 measured one five-trial
median of 1.38 ms. Job 3766 took the median of ten such scores, giving
0.82 ms. Job 3820 repeated the latter result across four processes.

The evaluator retains previous outputs. Reproducing that lifetime in
job 3790 showed about 1.87 ms of pinned allocation in each of the first
two timed calls. The next three calls reused buffers and took about
0.69 ms each. This explains why one more slow sample can move the
median. Job 3716 lacks an allocation trace for the fifth trial.
Registering pre-touched host memory lowered the cost of allocating
42 MiB from 34.95 to 8.43 ms in a controlled comparison. That build
also changed repair and early grid checks. Its advantage shrank once
buffers were reusable.

## v12 implementation details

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
  steps after the first in the final group. For short trajectories I can
  exchange neighbors and compute increments in FP32 inside cold patches.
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

The [public run command](README.md#reproduce-the-public-run) uses the
same entry point as the evaluator. The review archive includes the
experimental variants and their timing harnesses.
