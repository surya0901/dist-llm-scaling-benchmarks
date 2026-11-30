#!/bin/bash
#SBATCH -C gpu
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# Submitted by run_all.sh with -N <nodes>, -A, -q and --job-name.
# MODE=check  -> 2-minute sanity check;  MODE=full -> full benchmark sweep.

source "$PROJ_DIR/config.sh"
cd "$PROJ_DIR"
module load pytorch
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
PORT=29500
N=$SLURM_JOB_NUM_NODES

run () {  # run <nodes> <gpus_per_node> <timeout_s> <train.py args...>
  local nodes=$1 gpn=$2 tmo=$3; shift 3
  PORT=$((PORT + 1)); export MASTER_PORT=$PORT
  echo "===== $(date +%T) nodes=$nodes gpus/node=$gpn :: $*"
  timeout "$tmo" srun -N "$nodes" -n $((nodes * gpn)) --ntasks-per-node="$gpn" \
      --gpus-per-node="$gpn" --gpu-bind=none --cpus-per-task=32 \
      python train.py --data "$DATA_DIR" --results "$RESULTS" "$@" \
    || echo "!!!!! run failed or timed out: $*"
}

if [[ "$MODE" == "check" ]]; then
  for s in ddp fsdp; do run 1 4 240 --strategy $s --model 124m --micro_bs 8 --warmup 3 --iters 5 --tag check; done
  OK=$(grep -c '"tag": "check"' "$RESULTS" 2>/dev/null || true)
  if [[ "${OK:-0}" -ge 2 ]]; then echo "CHECK PASSED"; exit 0; else echo "CHECK FAILED - see this log"; exit 1; fi
fi

SMALL="--warmup 10 --iters 40"
BIG="--warmup 5 --iters 20"

if [[ $N -eq 1 ]]; then
  # Single-node: 1, 2, 4 GPUs (NVLink only)
  run 1 1 300 --strategy ddp  --model 124m --micro_bs 16 $SMALL
  run 1 1 300 --strategy ddp  --model 774m --micro_bs 4  $BIG
  for g in 2 4; do
    for s in ddp fsdp; do
      run 1 $g 300 --strategy $s --model 124m --micro_bs 16 $SMALL
      run 1 $g 300 --strategy $s --model 774m --micro_bs 4  $BIG
    done
  done
  # Memory pressure: 1.5B model on one node -> does DDP even fit?
  for s in ddp fsdp; do run 1 4 360 --strategy $s --model 1558m --micro_bs 2 $BIG; done
else
  # Multi-node: 8 or 16 GPUs (NVLink inside node + Slingshot between nodes)
  for s in ddp fsdp hsdp; do
    run $N 4 300 --strategy $s --model 124m --micro_bs 16 $SMALL
    run $N 4 360 --strategy $s --model 774m --micro_bs 4  $BIG
  done
  for s in ddp fsdp hsdp; do run $N 4 420 --strategy $s --model 1558m --micro_bs 2 $BIG; done
  # Large batch: where DDP runs out of memory but sharding does not
  for s in ddp fsdp; do run $N 4 360 --strategy $s --model 774m --micro_bs 12 $BIG --tag bigbatch; done
fi
echo "===== job done $(date +%T)"
