#!/bin/bash
# One-time setup for MedSAM2: its own conda env 'medsam2', the MedSAM2 code, and published weights.
# Run from the repo folder, after loading your machine's paths (needs internet: a login node on HPC):
#     source config/paths_hpc.sh      (or config/paths_mac.sh)
#     bash models/medsam2/setup.sh
# Safe to run again. Versions follow MedSAM2's README (Python 3.12, torch 2.5.1).
set -e
: "${MODELS_DIR:?Run 'source config/paths_<machine>.sh' first}"
ENV=medsam2
REPO="$MODELS_DIR/MedSAM2"
HF=https://huggingface.co/wanglab/MedSAM2/resolve/main

source "$CONDA_BASE/etc/profile.d/conda.sh"
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" -c conda-forge python=3.12
conda activate "$ENV"
python -m pip install torch==2.5.1 torchvision==0.20.1
python -m pip install nibabel scipy pillow

mkdir -p "$MODELS_DIR"
[ -d "$REPO" ] || git clone https://github.com/bowang-lab/MedSAM2.git "$REPO"
SAM2_BUILD_CUDA=0 python -m pip install -e "$REPO"     # installs MedSAM2's own 'sam2' package

mkdir -p "$REPO/checkpoints"
for f in MedSAM2_latest.pt MedSAM2_CTLesion.pt; do
    [ -f "$REPO/checkpoints/$f" ] || curl -L --fail -o "$REPO/checkpoints/$f" "$HF/$f"
done

python -c "from sam2.build_sam import build_sam2_video_predictor_npz; print('MedSAM2 ready')"
ls -lh "$REPO/checkpoints"
