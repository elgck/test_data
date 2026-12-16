#!/bin/bash
# Build a manifest, and (if a dataset ID is given) prepare it for fine-tuning. CPU only.
#
#   sbatch hpc/prepare.sbatch datasets/kits_ncct.toml 501     # manifest + fine-tuning prep
#   sbatch hpc/prepare.sbatch datasets/cancerverse.toml       # manifest only (a test set)
#
# Submit from the repo folder. EDIT -A / -p below once for your project (check your HPC docs).
#SBATCH -J ks_prepare
#SBATCH -A CHANGE_ME-SL3-CPU
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -e
cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh

CONFIG=${1:?Usage: sbatch hpc/prepare.sbatch <datasets/x.toml> [dataset id]}
DATASET_ID=${2:-}

python data/make_manifest.py "$CONFIG"

# The manifest is named after the config's 'name' (or its file name)
NAME=$(python -c "import sys, tomllib, pathlib; p = pathlib.Path(sys.argv[1]); print(tomllib.load(open(p, 'rb')).get('name', p.stem))" "$CONFIG")
MANIFEST="$KIDNEYSEG_WORK/manifests/$NAME.csv"
python data/check_data.py "$MANIFEST" | tail -n 20

if [ -n "$DATASET_ID" ]; then
    python models/totalseg_finetune/prepare.py --manifest "$MANIFEST" --dataset-id "$DATASET_ID" \
        --num-processes "${SLURM_CPUS_PER_TASK:-4}"
fi
