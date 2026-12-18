#!/bin/bash
# One-time setup for SAM2: its own conda env 'sam2', the official code, and published weights.
# Run from the repo folder, after loading your machine's paths (needs internet: a login node on HPC):
#     source config/paths_hpc.sh      (or config/paths_mac.sh)
#     bash models/sam2/setup.sh
# Safe to run again. SAM2 and MedSAM2 both install a package called 'sam2', so they MUST
# live in separate environments.
set -e
: "${MODELS_DIR:?Run 'source config/paths_<machine>.sh' first}"
ENV=sam2
WEIGHTS="$MODELS_DIR/weights/sam2"
URL=https://dl.fbaipublicfiles.com/segment_anything_2/092824

source "$CONDA_BASE/etc/profile.d/conda.sh"
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" -c conda-forge python=3.11
conda activate "$ENV"
python -m pip install "torch>=2.5.1" "torchvision>=0.20.1"
python -m pip install nibabel scipy pillow

mkdir -p "$MODELS_DIR" "$WEIGHTS"
[ -d "$MODELS_DIR/sam2" ] || git clone https://github.com/facebookresearch/sam2.git "$MODELS_DIR/sam2"
# SAM2_BUILD_CUDA=0 skips an optional CUDA extension that often fails to compile; SAM2 works without it
SAM2_BUILD_CUDA=0 python -m pip install -e "$MODELS_DIR/sam2"

for f in sam2.1_hiera_large.pt sam2.1_hiera_tiny.pt; do      # add base_plus / small if wanted
    [ -f "$WEIGHTS/$f" ] || curl -L --fail -o "$WEIGHTS/$f" "$URL/$f"
done

python -c "import sam2, torch; print('SAM2 ready | torch', torch.__version__)"
ls -lh "$WEIGHTS"
