"""Distributed throughput benchmark for GPT-2 models.

Strategies:
  ddp   - DistributedDataParallel (full replica per GPU, AllReduce on grads)
  fsdp  - FSDP FULL_SHARD (params/grads/optimizer sharded across ALL GPUs)
  hsdp  - FSDP HYBRID_SHARD (shard inside a node over NVLink, replicate across nodes)

Launch with srun (one task per GPU); rank info comes from Slurm env vars.
Rank 0 appends one JSON line per run to --results.

Example (1 node, 4 GPUs):
  srun -n 4 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none \
      python train.py --strategy fsdp --model 774m --micro_bs 4
"""
import argparse
import functools
import json
import os
import socket
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model import GPT, GPTConfig, MODEL_SIZES, Block

A100_BF16_PEAK = 312e12

p = argparse.ArgumentParser()
p.add_argument("--strategy", choices=["ddp", "fsdp", "hsdp"], required=True)
p.add_argument("--model", choices=list(MODEL_SIZES), default="124m")
p.add_argument("--data", default=os.path.join(os.environ.get("SCRATCH", "."), "owt"))
p.add_argument("--micro_bs", type=int, default=8, help="sequences per GPU per step")
p.add_argument("--block_size", type=int, default=1024)
p.add_argument("--warmup", type=int, default=10, help="untimed steps")
p.add_argument("--iters", type=int, default=40, help="timed steps")
p.add_argument("--act_ckpt", type=int, default=0, help="activation checkpointing")
p.add_argument("--profile", type=int, default=1, help="measure NCCL time share")
p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
p.add_argument("--results", default="results/results.jsonl")
p.add_argument("--tag", default="")
args = p.parse_args()

# ---------------------------------------------------------------- dist setup
rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", 0)))
world = int(os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", 1)))
local_rank = int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", 0)))
nnodes = int(os.environ.get("SLURM_NNODES", 1))
gpus_per_node = world // nnodes
os.environ.setdefault("MASTER_PORT", "29500")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")

if args.device == "cuda":
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    backend = "nccl"
else:
    device = torch.device("cpu")
    backend = "gloo"
dist.init_process_group(backend, rank=rank, world_size=world)
torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
is_main = rank == 0


def log(*a):
    if is_main:
        print(*a, flush=True)


# ---------------------------------------------------------------- data
train_path = os.path.join(args.data, "train.bin")
if os.path.exists(train_path):
    data = np.memmap(train_path, dtype=np.uint16, mode="r")
else:
    log(f"WARNING: {train_path} not found, using random tokens")
    data = np.random.randint(0, 50257, size=10_000_000, dtype=np.uint16)
rng = np.random.default_rng(1000 + rank)


def get_batch():
    ix = rng.integers(0, len(data) - args.block_size - 1, size=args.micro_bs)
    x = torch.stack([torch.from_numpy(data[i: i + args.block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1: i + 1 + args.block_size].astype(np.int64)) for i in ix])
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x, y


# ---------------------------------------------------------------- model
cfg = GPTConfig(block_size=args.block_size, **MODEL_SIZES[args.model])
model = GPT(cfg)
n_params = model.num_params()
flops_per_token = model.flops_per_token()
log(f"model {args.model}: {n_params/1e6:.1f}M params | strategy {args.strategy} | "
    f"{world} GPUs on {nnodes} node(s) | micro_bs {args.micro_bs}")

use_bf16 = device.type == "cuda"
if args.strategy == "ddp":
    model = model.to(device)
    if args.act_ckpt:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing
        apply_activation_checkpointing(model, check_fn=lambda m: isinstance(m, Block))
    model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
else:
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy, MixedPrecision
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    wrap = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={Block})
    # bf16 compute, fp32 gradient reduction (same reduction precision as DDP -> fair comm comparison)
    mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                        buffer_dtype=torch.bfloat16) if use_bf16 else None
    kw = dict(auto_wrap_policy=wrap, mixed_precision=mp, use_orig_params=True,
              device_id=device if device.type == "cuda" else None, limit_all_gathers=True)
    if args.strategy == "fsdp":
        kw["sharding_strategy"] = ShardingStrategy.FULL_SHARD
    else:
        from torch.distributed.device_mesh import init_device_mesh
        kw["sharding_strategy"] = ShardingStrategy.HYBRID_SHARD
        kw["device_mesh"] = init_device_mesh(device.type, (nnodes, gpus_per_node),
                                             mesh_dim_names=("replicate", "shard"))
    model = FSDP(model, **kw)
    if args.act_ckpt:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing
        apply_activation_checkpointing(model, check_fn=lambda m: isinstance(m, Block))
    autocast = nullcontext()  # FSDP MixedPrecision handles bf16

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1,
                        fused=(device.type == "cuda"))


def step():
    x, y = get_batch()
    with autocast:
        _, loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) if args.strategy == "ddp" else model.clip_grad_norm_(1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()


result = dict(model=args.model, strategy=args.strategy, gpus=world, nodes=nnodes,
              micro_bs=args.micro_bs, global_bs=args.micro_bs * world, block_size=args.block_size,
              act_ckpt=args.act_ckpt, params_M=round(n_params / 1e6, 1), tag=args.tag,
              host=socket.gethostname(), torch=torch.__version__, status="ok")
try:
    for _ in range(args.warmup):
        loss = step()
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    t0 = time.time()
    for _ in range(args.iters):
        loss = step()
    sync()
    dt = (time.time() - t0) / args.iters

    tokens_per_step = args.micro_bs * args.block_size * world
    tok_s = tokens_per_step / dt
    mfu = (flops_per_token * tok_s / world) / A100_BF16_PEAK
    peak_mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    # max peak memory across ranks
    t = torch.tensor([peak_mem], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    result.update(step_time_s=round(dt, 4), tokens_per_s=round(tok_s, 1),
                  tokens_per_s_per_gpu=round(tok_s / world, 1),
                  tflops_per_gpu=round(flops_per_token * tok_s / world / 1e12, 2),
                  mfu=round(mfu, 4), peak_mem_GiB=round(t.item(), 2), final_loss=round(loss.item(), 4))

    # NCCL kernel time share (rank 0) over a few profiled steps
    if args.profile and device.type == "cuda":
        from torch.profiler import profile, ProfilerActivity
        n_prof = 5
        sync()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            tp0 = time.time()
            for _ in range(n_prof):
                step()
            sync()
            wall = (time.time() - tp0) / n_prof
        nccl_us = sum(e.self_device_time_total if hasattr(e, "self_device_time_total") else e.self_cuda_time_total
                      for e in prof.key_averages() if "nccl" in e.key.lower())
        result["nccl_ms_per_step"] = round(nccl_us / 1000 / n_prof, 2)
        result["nccl_share"] = round((nccl_us / 1e6 / n_prof) / wall, 4)
except torch.cuda.OutOfMemoryError:
    result["status"] = "OOM"
    log("OUT OF MEMORY")

log(json.dumps(result))
if is_main:
    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    with open(args.results, "a") as f:
        f.write(json.dumps(result) + "\n")
dist.barrier()
dist.destroy_process_group()
