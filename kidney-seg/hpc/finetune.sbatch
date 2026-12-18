#!/bin/bash
# Fine-tune the Universal Model, SAM2 or MedSAM2 on a manifest's training scans (GPU).
# (TotalSegmentator fine-tuning uses nnU-Net instead: hpc/train.sbatch.)
# Anything after the manifest is passed to the model's finetune.py (see its --help).
#
#   sbatch hpc/finetune.sbatch universal kits_ncct
#   sbatch hpc/finetune.sbatch sam2      kits_ncct --size large
#   sbatch hpc/finetune.sbatch medsam2   kits_ncct
#   sbatch hpc/finetune.sbatch sam2      kits_ncct --steps 500 --save-every 500     # quick check
#
# Weights are saved regularly to $KIDNEYSEG_WORK/finetuned/<model>/model.pt.
# Submit from the repo folder. EDIT -A / -p / --time below once for your project.
#SBATCH -J ks_finetune
#SBATCH -A CHANGE_ME-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -e
cd "$SLURM_SUBMIT_DIR"

MODEL=${1:?Usage: sbatch hpc/finetune.sbatch <universal|sam2|medsam2> <manifest> [options]}
MANIFEST=${2:?give a manifest name or path}
shift 2

case "$MODEL" in
    universal) ENV=universal; SCRIPT=models/universal_model/finetune.py ;;
    sam2)      ENV=sam2;      SCRIPT=models/sam2/finetune.py ;;
    medsam2)   ENV=medsam2;   SCRIPT=models/medsam2/finetune.py ;;
    *) echo "Unknown model '$MODEL' (universal, sam2, medsam2)"; exit 1 ;;
esac

source hpc/activate.sh "$ENV"
[ -f "$MANIFEST" ] || MANIFEST="$KIDNEYSEG_WORK/manifests/$MANIFEST.csv"
python "$SCRIPT" --manifest "$MANIFEST" "$@"
