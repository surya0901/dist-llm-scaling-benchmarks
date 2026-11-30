#!/bin/bash
# STEP 2: run on a Perlmutter login node:   bash run_all.sh
# Submits a 2-minute GPU check first; the full sweep only starts if the check succeeds.
set -e
cd "$(dirname "$0")"
source config.sh
mkdir -p logs results
COMMON="-A $ACCOUNT -q $QOS"

CHECK=$(sbatch --parsable $COMMON -N 1 -t 00:10:00 --job-name=check --export=ALL,PROJ_DIR=$PROJ_DIR,MODE=check bench.sbatch)
echo "Submitted sanity check: job $CHECK"
for n in 1 2 4; do
  J=$(sbatch --parsable $COMMON -N $n --job-name=bench${n}node --dependency=afterok:$CHECK \
        --export=ALL,PROJ_DIR=$PROJ_DIR,MODE=full bench.sbatch)
  echo "Submitted $n-node benchmark: job $J (starts after the check passes)"
done
echo
echo "Watch progress with:   squeue --me"
echo "When nothing is left in squeue, run:   bash collect.sh"
