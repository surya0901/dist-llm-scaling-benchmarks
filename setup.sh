#!/bin/bash
# STEP 1: run once on a Perlmutter login node:   bash setup.sh
set -e
cd "$(dirname "$0")"
source config.sh
if [[ "$ACCOUNT" == "mXXXX_g" ]]; then
  echo "ERROR: open config.sh and set ACCOUNT to your NERSC project first."; exit 1
fi
module load pytorch
python -c "import torch; print('PyTorch', torch.__version__)"
pip install --user -q tiktoken datasets matplotlib
mkdir -p results logs
if [[ -f "$DATA_DIR/train.bin" ]]; then
  echo "Data already prepared in $DATA_DIR"
else
  echo "Downloading + tokenizing OpenWebText subset (about 5-15 minutes)..."
  python prepare_data.py --out "$DATA_DIR" --num_docs 100000 --num_proc 8
fi
echo
echo "SETUP DONE. Next run:   bash run_all.sh"
