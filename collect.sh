#!/bin/bash
# STEP 3: after all jobs finish:   bash collect.sh
# Makes the plots/tables and packs everything into one file.
cd "$(dirname "$0")"
module load pytorch
python analyze.py results/results.jsonl results/
tar czf ~/final_results.tar.gz results logs
echo
echo "DONE. Download ~/final_results.tar.gz to your laptop:"
echo "   scp $USER@perlmutter.nersc.gov:~/final_results.tar.gz ."
sacct -u $USER -S $(date -d '-3 days' +%F) --format=JobID,JobName%15,NNodes,Elapsed,State -X
