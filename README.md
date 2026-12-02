# Mini-DDP: Multi-GPU Neural Network Training from Scratch in CUDA + MPI

Final project for CSCI 596 (Scientific Computing and Visualization), Fall 2026.

> **Status:** Complete. Every milestone is done; the [Results](#results) section below is the final report. The work went: kernels and data-parallel training (Milestones 1 and 2), a tensor-core WMMA GEMM, mixed precision and GPipe pipeline parallelism (Milestone 3), then a roofline, a faster WMMA kernel, 2D layouts, bucket sweeps, 1 → 16 GPU scaling and accuracy parity (Milestone 4). See the [design spec](docs/superpowers/specs/2026-10-28-mini-ddp-cuda-mpi-design.md) and the plans for [Milestone 1](docs/superpowers/plans/2026-10-28-mini-ddp-milestone1.md), [Milestone 2](docs/superpowers/plans/2026-11-05-mini-ddp-milestone2.md), [Milestone 3 FP16](docs/superpowers/plans/2026-11-12-mini-ddp-milestone3-fp16.md), [Milestone 3 pipeline](docs/superpowers/plans/2026-11-12-mini-ddp-milestone3-pipeline.md), and Milestone 4 ([design](docs/superpowers/specs/2026-11-20-mini-ddp-milestone4-design.md), [kernels](docs/superpowers/plans/2026-11-20-mini-ddp-milestone4a-roofline.md), [experiments](docs/superpowers/plans/2026-11-20-mini-ddp-milestone4b-experiments.md)).

## Problem

Adding GPUs doesn't make neural network training proportionally faster.

Large models are trained on many GPUs at once with **data parallelism**: each GPU computes gradients on its own slice of the batch, then all GPUs average their gradients before updating the weights. As GPUs are added, each one computes less, but each still has to exchange the full gradient every step. Communication, not arithmetic, comes to dominate training time.

Frameworks like PyTorch DDP and NCCL hide this behind black boxes, so it is hard to see where the time goes or to change it. On USC CARC Discovery, where a node has at most 2 GPUs, any run beyond 2 GPUs also has to cross nodes over InfiniBand.

**Goal:** build the training stack ourselves, both the GPU kernels and the gradient exchange, then measure and reduce the communication cost from 1 to 16 GPUs.

## Methods

One MPI rank drives one GPU. The model is an MLP for CIFAR-10 (3072 → 4096 → 4096 → 4096 → 10, about 46.2M parameters).

**GPU kernels (CUDA)**
- GEMM, built up step by step: naive → shared-memory tiled → register-tiled → tensor-core (WMMA, FP16 in / FP32 accumulate), compared against cuBLAS
- Fused bias + ReLU, a numerically stable fused softmax + cross-entropy, and SGD
- Mixed precision: FP32 master weights with FP16 compute and loss scaling

**Communication (MPI)**
- Hand-written all-reduce: naive (gather to rank 0), tree (recursive doubling) and ring (reduce-scatter + all-gather), compared against `MPI_Allreduce` and NCCL
- Gradient bucketing, with each bucket's all-reduce overlapped with the rest of backpropagation (CUDA streams + a communication thread)
- An α–β (latency–bandwidth) cost model fitted from ping-pong measurements, within a node and across nodes

**Parallelism**
- Data parallelism across GPUs
- GPipe-style pipeline parallelism: layers split across GPUs, with micro-batches
- 2D (data × pipeline) parallelism using `MPI_Comm_split`

**Correctness:** every parallel configuration must reproduce the 1-GPU loss curve to floating-point tolerance. Kernels are checked against CPU references, and backpropagation is checked with finite differences.

## Results

All configurations must reach the same test accuracy as the 1-GPU run. An MLP on CIFAR-10 tops out around 55%, so the point is matching accuracy, not high accuracy. Kernel numbers are from one V100 (PCIe, 14 TFLOP/s FP32, 112 TFLOP/s tensor-core peak) or P100. Communication numbers are from P100 nodes with 2 GPUs each, connected by InfiniBand. Run-to-run variance between CARC jobs is about ±5–10%, depending on the node; each number is from a single job unless noted.

| Experiment | Result |
|---|---|
| E1. GEMM GFLOP/s vs. matrix size | [P100](results/gemm/p100.png), [V100](results/gemm/v100.png): our FP16 WMMA kernel reaches 34.1 TFLOP/s, 2.6× FP32 cuBLAS |
| E2. Roofline | [V100](results/roofline/v100.png): every 4096³ GEMM is compute-bound; the gap below each roof is the kernel's own inefficiency |
| E3. All-reduce vs. message size | [Plot](results/comm/allreduce_model.png): ring is fastest for large messages, 4.4× faster than naive at 8 GPUs |
| E4/E5. Strong and weak scaling, 1 → 16 GPUs | [Plot](results/scaling/scaling.png): plain data parallel is ~5× slower per step than 1 GPU from 4 GPUs on |
| E6. Overlap and bucket size | [Sweep](results/overlap/bucket_sweep.png), timelines [off](results/overlap/timeline_off.png) / [on](results/overlap/timeline_on.png): 5 MB buckets cut the step by 23% |
| E7. Pipeline bubble | [Plot](results/pipeline/bubble.png): follows (P−1)/(M+P−1), but stays above it |
| E8. 2D layouts at 8 GPUs | [Plot](results/2d/layouts.png): dp=2 × pp=4 is 2.7× faster than dp=8 |
| E9. FP32 vs. FP16 | [Step times](results/fp16/summary.txt): FP16 makes a step 3.8× faster with our kernels; FP16 all-reduce is estimated, not run |
| Accuracy parity | [Table](results/accuracy/summary.csv): every configuration is within 0.001 of 1 GPU |

### Kernels (Alex)

**The GEMM ladder.** Each step targets the bottleneck the previous kernel left. At 4096³:

| Kernel | P100 GFLOP/s | % of cuBLAS FP32 | V100 GFLOP/s | % of cuBLAS FP32 |
|---|---|---|---|---|
| naive (one thread per output, all loads from DRAM) | 442 | 5% | 2,038 | 15% |
| shared-memory tiled | 1,682 | 20% | 3,543 | 27% |
| register-tiled (each thread keeps an 8×8 block of C in registers) | 5,172 | 63% | 7,719 | 58% |
| cuBLAS FP32 | 8,220 | 100% | 13,236 | 100% |
| WMMA tensor cores (FP16 in, FP32 accumulate) | — | — | 34,073 | 257% |
| cuBLAS FP16 | — | — | 88,307 | 667% |

Tiling stops reloading the same data from DRAM. Register tiling keeps partial sums in registers, so each value loaded from shared memory feeds 8 multiply-adds instead of one. Tensor cores have 8× the FP32 peak, so even an imperfect WMMA kernel beats the best FP32 kernel. The P100 has no tensor cores, so our WMMA kernel refuses to run there.

**The WMMA kernel, step by step** (V100, 4096³):

| Version | TFLOP/s | % of tensor peak |
|---|---|---|
| scalar 2-byte tile loads (Milestone 3) | 22.1 | 20% |
| + 16-byte loads for aligned tiles that are fully inside the matrix | 29–32 | 27% |
| + register double buffering of the next K tile | 34.1 | 30% |
| cuBLAS FP16 (reference) | 88.3 | 79% |

Each version was judged on the median of 3 jobs. Most of the remaining gap to cuBLAS is the 64×64 block tile: a 128×128 tile reuses each loaded byte twice as often. That is future work.

**Roofline** ([plot](results/roofline/v100.png), [csv](results/roofline/v100.csv)). CARC blocks GPU performance counters (`ERR_NVGPUCTRPERM`), so Nsight Compute could not measure DRAM traffic. The plotted bytes are the analytical minimum (read A and B once, write C once), which overstates arithmetic intensity. At 4096³ every kernel is still far to the right of the ridge point, even if real traffic were several times the minimum. So no kernel is limited by memory bandwidth; each one's distance below its compute roof is its own inefficiency (instruction overhead, shared-memory bank conflicts, too little reuse per tile).

**FP16 training** ([summary](results/fp16/summary.txt); 1 V100, batch 512, hidden 4096, median of steps 5–29):

| Run | Compute (ms) | Step (ms) | Step speedup vs. FP32 regtile |
|---|---|---|---|
| FP32, our register-tiled GEMM | 21.9 | 22.5 | 1.0× |
| FP32, cuBLAS | 10.6 | 11.3 | 2.0× |
| FP16, our WMMA GEMM | 4.8 | 5.9 | 3.8× |
| FP16, cuBLAS | 2.3 | 3.4 | 6.6× |

Forward and backward get 4.5× faster, but the whole step only 3.8×. The rest of the step is the SGD update, about 1 ms, and FP16 does not shrink it. It is a memory-bound pass over all 46M parameters, and mixed precision adds an FP32 → FP16 copy of the weights to it. As the GEMMs shrink, this fixed part becomes a larger share of the step: 3% with FP32, 18% with FP16 WMMA.

**FP16 accuracy.** After 5 CIFAR-10 epochs, FP16 reaches 0.4748 test accuracy against 0.4742 for FP32 on the same V100, within 0.001. The tolerance was 0.02. A fixed loss scale of 1024 was enough; we did not need dynamic loss scaling.

**FP16 all-reduce (estimated, not run).** Sending FP16 gradients would halve the bytes per step, from ~185 MB to ~92 MB. With the fitted α–β–γ model (below), a ring all-reduce at 8 GPUs drops from ~144 ms to ~72 ms. The measured all-reduce runs about 1.3× the model, so the real 8-GPU step would drop from ~210 ms to roughly 110 ms. That is about 1.9× faster, but still ~6× the 17 ms of compute. Halving the bytes helps, but it does not change who dominates.

### Communication (Shaozhe)

**All-reduce algorithms vs. the α–β model** ([plot](results/comm/allreduce_model.png), [parameters](results/comm/alpha_beta.txt)). Ping-pong gives α = 0.5 µs and 2.6 GB/s within a node, and α = 1.4 µs and 5.2 GB/s across nodes. For a 64 MB message at 8 GPUs:

| Algorithm | Time (ms) | Measured / α–β–γ model |
|---|---|---|
| naive (gather to rank 0, broadcast back) | 386 | 0.92 |
| tree (recursive doubling) | 258 | 1.83 |
| ring (reduce-scatter + all-gather) | 88 | 1.67 |
| `MPI_Allreduce` | 126 | — |

The plain α–β model underestimates every algorithm by 2–7×, because it ignores the time spent adding buffers on the host. Adding a reduction term γ, fitted from the 2-rank run, brings naive within 16% for large messages and ring and tree within 1.2× at 4 GPUs. At 8 and 16 GPUs, ring and tree still run 1.5–1.8× slower than the model, because several ranks share each node's InfiniBand link, which the model treats as free. Ring is the best algorithm for large messages: each rank sends only 2(p−1)/p of the data, so its time barely grows from 8 to 16 GPUs (88 → 86 ms). Our ring also beats `MPI_Allreduce` by 30%.

**Why plain data parallel doesn't scale** ([plot](results/scaling/scaling.png), [summary](results/scaling/summary.csv)). The model has 46.2M parameters, so each step all-reduces ~185 MB of FP32 gradients, staged through host memory. A 1-GPU step computes for 17–37 ms. In strong scaling (fixed global batch), 8 GPUs take 212 ms per step against 38 ms on 1 GPU, ~5.5× slower; 16 GPUs take 196 ms, ~5× slower. Communication is 92% of the 8-GPU step. From 4 to 16 GPUs the step stays near 200 ms, because ring traffic per rank barely grows with p. Weak scaling (fixed batch per GPU) looks the same: compute stays at 17 ms, and communication adds 125–200 ms on top. NCCL is faster than our ring (150 vs. 198 ms per step at 8 GPUs) but is limited by the same links, so it does not change the picture ([summary](results/nccl/summary.txt)).

**Overlap and bucket size** ([sweep](results/overlap/bucket_sweep.png), [csv](results/overlap/bucket_sweep.csv)). Overlap starts each bucket's all-reduce, on a communication thread, as soon as backward has produced that bucket's gradients. At 8 GPUs, 5 MB buckets are best: 158 ms per step against 206 ms with overlap off (−23%). With 1 MB buckets, each of the 185 buckets pays about 0.25 ms of fixed cost (14 ring messages and a stream sync), so overlap barely helps. With 100 MB buckets, the first bucket is ready only near the end of backward, so little is left to overlap. In the Nsight Systems timelines of one step on 2 GPUs, [overlap off](results/overlap/timeline_off.png) and [on](results/overlap/timeline_on.png), the communication thread starts the first bucket's all-reduce while backward is still running. The gain is capped because forward and backward together take only ~15 ms, while communication takes ~150 ms, so most of the all-reduce has nothing left to hide behind.

**Pipeline bubble** ([plot](results/pipeline/bubble.png), [summary](results/pipeline/summary.csv)). With P stages and M micro-batches, GPipe leaves each GPU idle for a fraction (P−1)/(M+P−1) of the step. The measured bubble follows this shape but stays above it, because the stages are unequal: the last one holds only the 4096→10 layer. Pipelining is 3–5× faster than data parallelism on the same GPUs, because only activations cross between GPUs, not the full gradients. At batch 512 the best is M = 2 (39 ms at P = 2, 43 ms at P = 4). With more micro-batches each GEMM becomes smaller than the kernel's 128-row tile, so compute time grows faster than the bubble shrinks.

**2D layouts at 8 GPUs** ([plot](results/2d/layouts.png), [summary](results/2d/summary.csv)). `MPI_Comm_split` divides the 8 ranks into data-parallel groups and pipeline groups.

| Layout | Step (ms) | Communication (ms) |
|---|---|---|
| dp=8 (pure data parallel) | 202 | 185 |
| dp=4 × pp=2, M = 2 | 133 | 116 |
| dp=2 × pp=4, M = 2 | 74 | 65 |

dp=2 × pp=4 is 2.7× faster than pure data parallel. Each pipeline stage all-reduces only its own layers' gradients, between 2 replicas on the same node, instead of all ~185 MB over 8 GPUs on 4 nodes.

**Accuracy parity** ([summary](results/accuracy/summary.csv); CIFAR-10, 5 epochs, hidden 1024, 3 layers, batch 256, lr 0.02):

| Configuration | GPUs | Test accuracy | Diff vs. 1 GPU |
|---|---|---|---|
| 1 GPU (P100) | 1 | 0.4742 | — |
| dp=8, ring | 8 | 0.4745 | +0.0003 |
| pp=4, M = 4 | 4 | 0.4734 | −0.0008 |
| dp=4 × pp=2, M = 4 | 8 | 0.4748 | +0.0006 |
| 1 V100, FP32 | 1 | 0.4742 | 0.0000 |
| 1 V100, FP16 | 1 | 0.4748 | +0.0006 |

Every configuration is within 0.001 of 1 GPU. The tolerance was 0.01 for FP32 and 0.02 for FP16. The small differences come from summing floating-point gradients in a different order.

### So what

- **Fast kernels are the easy win.** Three steps of standard GEMM optimization took us from 5% to 63% of cuBLAS on a P100. Tensor cores then made a full training step 3.8× faster, with no change in accuracy.
- **Communication decides whether more GPUs help.** This model computes for ~17 ms per step but exchanges ~185 MB of gradients. Over host-staged InfiniBand, plain data parallel is slower on 16 GPUs than on 1. Better algorithms (ring, NCCL) and overlap each recover 20–30%, but none of them changes the ratio of bytes to FLOPs.
- **The layout matters more than the algorithm.** Splitting the model across GPUs, so that each GPU exchanges only its own layers' gradients, mostly within a node, was the largest single gain: 2.7× at 8 GPUs. FP16 gradients would roughly halve the remaining communication.
- **Every speedup kept the answer.** All layouts and precisions reach the same test accuracy as 1 GPU, which is what makes the timing comparisons fair.

## Build and Run

> Everything below works today. Multi-node jobs need `--partition=gpu`, because the `debug` partition only allows one node.

**Dependencies:** C compiler, OpenMPI, CUDA toolkit (with cuBLAS), Make. Runs on CARC Discovery (P100, V100, A100, A40 or L40S).

```bash
# Laptop (communication code and data loader only, no GPU needed)
brew install open-mpi
make check-cpu

# CARC Discovery
source scripts/env.sh
make gpu
mkdir -p logs
sbatch --account=<class account> scripts/slurm/run.sh ./bin/test_mlp

# Train on 1 GPU (reaches ~0.46 test accuracy, ~2.6 ms/step on an A40)
./bin/train --data <path>/cifar-10-batches-bin --epochs 5 --batch 256 --hidden 1024 --layers 2 --lr 0.02

# Check that N-GPU training matches 1 GPU, for every all-reduce algorithm (prints 4 PASS lines)
sbatch --account=<class account> scripts/slurm/run.sh scripts/test_dp.sh 2
sbatch --account=<class account> --partition=gpu --nodes=2 --ntasks=4 --ntasks-per-node=2 \
  scripts/slurm/run.sh scripts/test_dp.sh 4

# Data-parallel on 4 GPUs across 2 nodes, with ring all-reduce (--batch must divide by the GPU count)
sbatch --account=<class account> --partition=gpu --nodes=2 --ntasks=4 --ntasks-per-node=2 \
  scripts/slurm/run.sh srun --mpi=pmix ./bin/train --data <path>/cifar-10-batches-bin --allreduce ring
```

## Team

| Member | Role |
|---|---|
| Alex Ye | Kernels (T1) |
| Shaozhe Zhang | Communication (T2) |

**Who did what:**
- **Alex Ye (kernels):** all CUDA kernels (the naive, tiled, register-tiled and WMMA GEMMs, bias + ReLU, softmax + cross-entropy, SGD), the MLP forward and backward pass, mixed precision with loss scaling, the GEMM benchmark and roofline, the V100 FP16 experiments (E1, E2, E9), and the FP16 accuracy runs.
- **Shaozhe Zhang (communication):** the naive, tree and ring all-reduce, the α–β–γ model fit, the NCCL baseline, gradient bucketing and overlap, GPipe pipeline and 2D parallelism with `MPI_Comm_split`, and the scaling, bucket, bubble, layout and accuracy experiments (E3–E8).
- **Both:** the design spec, data-parallel correctness tests, the in-class presentation and this report.

## Milestones

- [x] Oct 28 — topic chosen, design spec and Milestone 1 plan written
- [x] Nov 10 — data-parallel training matches the 1-GPU loss curve (done Nov 5: 2 and 4 GPUs, all four all-reduce algorithms)
- [x] Nov 17 — overlap + bucketing; first 1 → 8 GPU scaling plot
- [x] Nov 20 — agree on topic with the instructor (discussed and agreed)
- [x] Nov 24 — tensor-core FP16 GEMM; GPipe pipeline (done Nov 19)
- [x] Nov 30 — one-minute in-class presentation ([slide](Mini-DDP%20One-Minute%20Pitch.pdf))
- [x] Dec 1 — final report written (Results section above)
- [ ] Dec 11 — final repo due; submit URL to Brightspace

## References

- [Assignment handout](Final.pdf)
- [Design spec](docs/superpowers/specs/2026-10-28-mini-ddp-cuda-mpi-design.md)
- [Milestone 1 implementation plan](docs/superpowers/plans/2026-10-28-mini-ddp-milestone1.md)
- [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [CARC GPU programming guide](https://www.carc.usc.edu/user-guides/advanced-hpc-programming/gpu-programming)
- Li et al., [PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/abs/2006.15704), VLDB 2020
- Huang et al., [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965), NeurIPS 2019
- Patarasuk & Yuan, Bandwidth Optimal All-reduce Algorithms for Clusters of Workstations, JPDC 2009
