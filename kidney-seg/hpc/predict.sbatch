#!/bin/bash
# Run any model on a manifest's scans (GPU). Anything after the manifest is passed to the model's
# predict.py (see its --help), e.g. --split all, --prompts gt, --checkpoint <fine-tuned file>.
#
#   sbatch hpc/predict.sbatch totalseg    kits_ncct                       # TotalSegmentator zero-shot
#   sbatch hpc/predict.sbatch totalseg_ft kits_ncct --dataset-id 501      # fine-tuned TotalSegmentator
#   sbatch hpc/predict.sbatch universal   kits_ncct
#   sbatch hpc/predict.sbatch sam2        kits_ncct --prompts gt
#   sbatch hpc/predict.sbatch medsam2     kits_ncct --prompts totalseg    # needs totalseg run first
#   sbatch hpc/predict.sbatch sam2        kits_ncct --prompts gt --checkpoint $KIDNEYSEG_WORK/finetuned/sam2_large/model.pt
#
# The manifest can be a name (looked up in $KIDNEYSEG_WORK/manifests/) or a path. Default split: test.
# Interrupted? Submit again: finished scans are skipped.
# Submit from the repo folder. EDIT -A / -p below once for your project.
#SBATCH -J ks_predict
#SBATCH -A CHANGE_ME-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

set -e
cd "$SLURM_SUBMIT_DIR"

MODEL=${1:?Usage: sbatch hpc/predict.sbatch <model> <manifest> [options for predict.py]}
MANIFEST=${2:?give a manifest name or path}
shift 2

case "$MODEL" in
    totalseg)    ENV=totalseg;  SCRIPT=models/totalseg_zeroshot/predict.py ;;
    totalseg_ft) ENV=totalseg;  SCRIPT=models/totalseg_finetune/predict.py ;;
    universal)   ENV=universal; SCRIPT=models/universal_model/predict.py ;;
    sam2)        ENV=sam2;      SCRIPT=models/sam2/predict.py ;;
    medsam2)     ENV=medsam2;   SCRIPT=models/medsam2/predict.py ;;
    *) echo "Unknown model '$MODEL' (totalseg, totalseg_ft, universal, sam2, medsam2)"; exit 1 ;;
esac

source hpc/activate.sh "$ENV"
[ -f "$MANIFEST" ] || MANIFEST="$KIDNEYSEG_WORK/manifests/$MANIFEST.csv"
python "$SCRIPT" --manifest "$MANIFEST" "$@"
