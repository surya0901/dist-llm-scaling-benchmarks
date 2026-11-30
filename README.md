# Distributed Training & Scaling Benchmarks of Mini-LLMs

**When does sharding a model across GPUs pay off?**
We benchmark three PyTorch data-parallel strategies for GPT-2 style models at 124M, 774M and 1.5B parameters on 1 to 16 NVIDIA A100 GPUs (up to 4 nodes) on NERSC Perlmutter.

| Strategy | What each GPU stores | Communication per step |
|---|---|---|
| **DDP** | Full model, gradients, optimizer state | AllReduce of all gradients |
| **FSDP** (`FULL_SHARD`) | 1/N of everything, across all N GPUs | AllGather weights + ReduceScatter gradients |
| **HSDP** (`HYBRID_SHARD`) | 1/4 of everything, sharded inside a node | FSDP traffic over NVLink + AllReduce between nodes |

Course project for Rutgers 16:332:534 Distributed Deep Learning, Fall 2026. Team: Surya Gopinath and Sathya Gopinath.

## Key results

All numbers below are measured on Perlmutter (A100 40 GB, 4 GPUs per node, NVLink inside a node, Slingshot-11 between nodes). Raw data: [`results/results.jsonl`](results/results.jsonl), full table: [`results/summary.md`](results/summary.md).

**1. On 16 GPUs, sharding beat DDP at every model size.**

| Model | DDP tokens/s | FSDP tokens/s | HSDP tokens/s | FSDP speedup |
|---|---|---|---|---|
| 124M | 2.00M | 2.21M | 2.18M | 1.11x |
| 774M | 279k | 373k | 356k | 1.34x |
| 1.5B | 97k | 114k | 110k | 1.17x |

**2. DDP lost 22% of its per-GPU throughput going from 1 to 16 GPUs at 774M (77.8% scaling efficiency); FSDP lost 5% from 2 to 16 GPUs.** Most of DDP's drop happens after the node boundary (4 to 8 GPUs).

**3. Sharding cut peak memory per GPU by 2.4x (774M) and 4.4x (1.5B)** at 16 GPUs. DDP's 1.5B run used 33.3 GiB of 39.5 GiB available.

**4. Spending the saved memory on a larger batch gave the biggest win.** At 774M with 12 sequences per GPU, DDP ran out of memory on 8 and 16 GPUs. FSDP fit in 26 GiB, reached **53% MFU (166 TFLOPS/GPU)** and **510k tokens/s on 16 GPUs, 1.83x DDP's best 774M run.**

**5. At 1.5B, leaving the node cost every strategy 28 to 33% of its MFU.** HSDP was fastest on 2 nodes (70.2k tokens/s vs 53.7k for DDP, +31%); FSDP edged ahead on 4 nodes.

Plots below are drawn from `results/results.jsonl`; `analyze.py` regenerates them.

![Speedup over DDP on 16 GPUs](results/plots/speedup_16gpu.png)
![GPT-2 774M scaling](results/plots/scaling_774m.png)
![GPT-2 1.5B scaling](results/plots/scaling_1558m.png)
![GPT-2 124M scaling](results/plots/scaling_124m.png)

## GPU usage

| Slurm job | GPUs | Run time | GPU-hours |
|---|---|---|---|
| Sanity check | 4 | ~1 min | 0.07 |
| 1 node | 1 to 4 | 4.9 min | 0.33 |
| 2 nodes | 8 | 6.7 min | 0.90 |
| 4 nodes | 16 | 6.2 min | 1.65 |
| **Total** | | | **≈ 2.95** |

Run times come from the job logs in [`logs/`](logs/) (trimmed to run headers, results and errors; profiler noise removed); whole nodes are counted because Slurm bills whole nodes. GPU utilization is reported as MFU (model FLOPs achieved ÷ 312 TFLOPS bf16 peak): 53% best, 34 to 42% typical on one node, 20 to 23% for 1.5B on 4 nodes.

## Method

- **Model:** GPT-2 architecture in the style of nanoGPT ([`model.py`](model.py)), 1,024-token context, weight tying, PyTorch SDPA attention.
- **Data:** OpenWebText sample (first ~100k documents), 112M training tokens, GPT-2 BPE via tiktoken, stored as memory-mapped uint16 ([`prepare_data.py`](prepare_data.py)).
- **Precision:** bf16 compute. DDP uses autocast; FSDP uses `MixedPrecision(param_dtype=bf16, reduce_dtype=fp32)` so gradient reduction precision matches DDP.
- **Timing:** 10 warm-up + 40 timed steps for 124M; 5 + 20 for 774M and 1.5B. Same sequences per GPU for every strategy at a given model size.
- **Metrics:** tokens/s, TFLOPS and MFU per GPU (6N + 12·L·H·Q·T FLOPs per token), peak `torch.cuda` memory (max across ranks), and NCCL kernel time share from `torch.profiler` over 5 extra steps.
- **Environment:** NERSC `pytorch/2.13.0` module (CUDA 13.0), launched with `srun`, one task per GPU, NCCL backend.

## Limitations

- One run per configuration, so differences under about 5% may be noise.
- Short timed windows measure steady-state throughput, not convergence or final loss.
- FSDP keeps bf16 weight copies while DDP casts with autocast; this likely explains part of FSDP's lead at 124M.
- NCCL share counts communication that overlaps with compute, so it indicates network pressure rather than exact time lost.
- Not tested: pipeline or tensor parallelism, and 80 GB A100 nodes.

## Reproduce on Perlmutter

```bash
# on a Perlmutter login node, inside this repo
bash go.sh                 # prints your NERSC accounts
bash go.sh <account>_g     # prepares data, submits a sanity check + 1/2/4-node benchmark jobs
squeue --me                # wait until empty
bash collect.sh            # builds results/summary.md and plots
```

| File | Purpose |
|---|---|
| `train.py` | Benchmark for one configuration (`--strategy ddp|fsdp|hsdp --model 124m|774m|1558m --micro_bs N`) |
| `bench.sbatch` | Slurm job: runs every configuration for 1, 2 or 4 nodes |
| `run_all.sh` | Submits the sanity check, then the three benchmark jobs (they start only if the check passes) |
| `setup.sh`, `go.sh`, `config.sh` | Environment, data preparation, account setting |
| `analyze.py`, `collect.sh` | Plots and summary table |
