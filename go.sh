#!/bin/bash
# One command: bash go.sh <nersc_account>   (e.g. m1234_g)
set -e
cd "$(dirname "$0")"
if [[ -z "$1" ]]; then
  echo "Your NERSC accounts:"; sacctmgr -n show assoc user=$USER format=account 2>/dev/null | sort -u
  echo "Now run: bash go.sh <account>"; exit 1
fi
sed -i "s/^export ACCOUNT=.*/export ACCOUNT=\"$1\"/" config.sh
bash setup.sh
bash run_all.sh
