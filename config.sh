# ===== EDIT THIS ONE LINE =====
# Your NERSC project account. Run `iris` or check iris.nersc.gov.
# For GPU jobs it usually ends in _g, e.g. m1234_g
export ACCOUNT="mXXXX_g"
# ==============================

export QOS="${QOS:-debug}"          # debug = fastest queue (30 min max). Use "regular" if debug is busy.
export DATA_DIR="$SCRATCH/owt"
export PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RESULTS="$PROJ_DIR/results/results.jsonl"
