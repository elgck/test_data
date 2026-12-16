#!/bin/bash
# Run a model on a manifest's scans (GPU).
#
#   sbatch hpc/predict.sbatch zeroshot kits_ncct               # TotalSegmentator, test split
#   sbatch hpc/predict.sbatch zeroshot cancerverse all
#   sbatch hpc/predict.sbatch finetune kits_ncct test 501      # fine-tuned model, all trained folds
#
# The manifest can be a name (looked up in $KIDNEYSEG_WORK/manifests/) or a path.
# Interrupted? Submit again: finished scans are skipped.
# Submit from the repo folder. EDIT -A / -p below once for your project.
#SBATCH -J ks_predict
#SBATCH -A CHANGE_ME-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -e
cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh

MODEL=${1:?Usage: sbatch hpc/predict.sbatch <zeroshot|finetune> <manifest> [split] [dataset id]}
MANIFEST=${2:?give a manifest name or path}
SPLIT=${3:-test}
DATASET_ID=${4:-}

[ -f "$MANIFEST" ] || MANIFEST="$KIDNEYSEG_WORK/manifests/$MANIFEST.csv"

case "$MODEL" in
    zeroshot)
        python models/totalseg_zeroshot/predict.py --manifest "$MANIFEST" --split "$SPLIT" ;;
    finetune)
        [ -n "$DATASET_ID" ] || { echo "finetune needs a dataset id (4th argument)"; exit 1; }
        # Use every fold that has finished training
        MODEL_DIR=$(ls -d "$nnUNet_results"/Dataset$(printf %03d "$DATASET_ID")_*/nnUNetTrainer_TotalSegHead__nnUNetPlans_TotalSeg__3d_fullres | head -n 1)
        FOLDS=$(ls "$MODEL_DIR"/fold_*/checkpoint_final.pth 2>/dev/null | sed -E 's#.*/fold_([0-9]+)/.*#\1#' | tr '\n' ' ')
        [ -n "$FOLDS" ] || { echo "No finished folds in $MODEL_DIR"; exit 1; }
        echo "Using folds: $FOLDS"
        python models/totalseg_finetune/predict.py --manifest "$MANIFEST" --split "$SPLIT" \
            --dataset-id "$DATASET_ID" --folds $FOLDS ;;
    *)
        echo "First argument must be zeroshot or finetune"; exit 1 ;;
esac
