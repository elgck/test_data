#!/bin/bash
# Fine-tune TotalSegmentator: one GPU job per fold (array 0-4 = all five folds in parallel).
#
#   sbatch hpc/train.sbatch 501                                   # 5 folds, TotalSegHead trainer
#   sbatch --array=0 hpc/train.sbatch 501                         # fold 0 only
#   sbatch --array=0 hpc/train.sbatch 501 nnUNetTrainer_TotalSegHead_QuickTest   # pipeline check
#
# Ran out of time? Submit the same command again: it continues from the last checkpoint.
# Submit from the repo folder. EDIT -A / -p / --time below once for your project.
#SBATCH -J ks_train
#SBATCH -A CHANGE_ME-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_fold%a.out

set -e
cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh

DATASET_ID=${1:?Usage: sbatch hpc/train.sbatch <dataset id> [trainer]}
TRAINER=${2:-nnUNetTrainer_TotalSegHead}
PLANS=${PLANS:-nnUNetPlans_TotalSeg}
FOLD=${SLURM_ARRAY_TASK_ID:-0}
PRETRAINED="$TOTALSEG_HOME_DIR/nnunet/results/Dataset291_TotalSegmentator_part1_organs_1559subj/nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth"

FOLD_DIR=$(ls -d "$nnUNet_results"/Dataset$(printf %03d "$DATASET_ID")_*/"${TRAINER}__${PLANS}__3d_fullres"/fold_"$FOLD" 2>/dev/null | head -n 1 || true)

if [ -n "$FOLD_DIR" ] && [ -f "$FOLD_DIR/checkpoint_final.pth" ]; then
    echo "Fold $FOLD already finished: $FOLD_DIR"
    exit 0
elif [ -n "$FOLD_DIR" ] && [ -f "$FOLD_DIR/checkpoint_latest.pth" ]; then
    echo "Continuing fold $FOLD from $FOLD_DIR/checkpoint_latest.pth"
    # nnU-Net refuses -pretrained_weights together with --c, and doesn't need it when continuing
    nnUNetv2_train "$DATASET_ID" 3d_fullres "$FOLD" -p "$PLANS" -tr "$TRAINER" --c
else
    echo "Starting fold $FOLD from TotalSegmentator weights"
    nnUNetv2_train "$DATASET_ID" 3d_fullres "$FOLD" -p "$PLANS" -tr "$TRAINER" -pretrained_weights "$PRETRAINED"
fi
