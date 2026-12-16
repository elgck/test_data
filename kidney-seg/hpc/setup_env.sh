#!/bin/bash
# ONE-TIME setup on the HPC. Run on a LOGIN node (it needs internet), from the repo folder:
#     bash hpc/setup_env.sh
# Safe to run again: it skips what's already done.
set -e
cd "$(dirname "$0")/.."            # repo root, wherever this was run from
source config/paths_hpc.sh

echo "== 1. Python environment '$CONDA_ENV'"
source "$CONDA_BASE/etc/profile.d/conda.sh"
if ! conda env list | grep -q "^$CONDA_ENV "; then
    conda create -y -n "$CONDA_ENV" -c conda-forge python=3.11
fi
conda activate "$CONDA_ENV"
python -m pip install --upgrade TotalSegmentator nibabel pandas

echo "== 2. Folders"
mkdir -p "$KIDNEYSEG_WORK" "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results" \
         "$TOTALSEG_HOME_DIR" logs

echo "== 3. TotalSegmentator weights (compute nodes usually have no internet, so download now)"
if command -v totalseg_download_weights >/dev/null; then
    totalseg_download_weights -t total
else
    echo "totalseg_download_weights not available: run TotalSegmentator once on any scan here instead"
fi

echo "== 4. Custom nnU-Net trainers"
python models/totalseg_finetune/install_trainers.py

echo "== Checks"
python -c "import torch; print('PyTorch', torch.__version__, '| GPU visible here:', torch.cuda.is_available(), '(False is normal on a login node)')"
ls "$TOTALSEG_HOME_DIR/nnunet/results/" || echo "No TotalSegmentator weights found yet"
[ -d "$DATA" ] && echo "Data found at $DATA" || echo "WARNING: no data at $DATA - edit config/paths_hpc.sh"
