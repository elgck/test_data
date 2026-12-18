#!/bin/bash
# One-time setup for the CLIP-Driven Universal Model: conda env 'universal', its code, published weights.
# Run from the repo folder, after loading your machine's paths (needs internet: a login node on HPC):
#     source config/paths_hpc.sh      (or config/paths_mac.sh)
#     bash models/universal_model/setup.sh
#
# The original repo pins old versions (Python 3.7, torch 1.11, MONAI 0.8-0.9). This uses newer ones
# that its model code should run with; if the import check at the end fails, see the comment there.
set -e
: "${MODELS_DIR:?Run 'source config/paths_<machine>.sh' first}"
ENV=universal
REPO="$MODELS_DIR/CLIP-Driven-Universal-Model"
WEIGHTS="$MODELS_DIR/weights/universal"
HF=https://huggingface.co/ljwztc/CLIP-Driven-Universal-Model/resolve/main

source "$CONDA_BASE/etc/profile.d/conda.sh"
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" -c conda-forge python=3.10
conda activate "$ENV"
python -m pip install "torch>=2.1" torchvision
python -m pip install "monai[nibabel,einops]==1.3.2" nibabel scipy

mkdir -p "$MODELS_DIR" "$WEIGHTS"
[ -d "$REPO" ] || git clone https://github.com/ljwztc/CLIP-Driven-Universal-Model.git "$REPO"

for f in clip_driven_universal_swin_unetr.pth clip_driven_universal_unet.pth; do
    [ -f "$WEIGHTS/$f" ] || curl -L --fail -o "$WEIGHTS/$f" "$HF/$f?download=true"
done

# Import check. If it fails, the error names the missing package or MONAI change; try
# 'pip install <package>', or an older MONAI (e.g. pip install "monai==1.2.0").
python -c "import sys; sys.path.insert(0, '$REPO'); from model.Universal_model import Universal_model; print('Universal Model ready')"
ls -lh "$WEIGHTS"
