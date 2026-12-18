#!/bin/bash
# Install every model's conda environment (code + published weights), or just the ones you name.
# Run it (don't source it), from anywhere. Needs internet: on the HPC use a login node.
#
#     bash install_envs.sh mac                        # all models, on your Mac
#     bash install_envs.sh hpc                        # all models, on the HPC
#     bash install_envs.sh mac sam2 medsam2           # only these
#
# Safe to re-run: finished steps are skipped. Each environment is separate, so one failing
# doesn't affect the others - check the summary at the end.

MACHINE="${1:?Usage: bash install_envs.sh <mac|hpc> [totalseg universal sam2 medsam2]}"
shift
MODELS="${*:-totalseg universal sam2 medsam2}"

REPO="$(cd "$(dirname "$0")" && pwd)"        # the folder this script is in
cd "$REPO"
source "config/paths_$MACHINE.sh" || exit 1
source "$CONDA_BASE/etc/profile.d/conda.sh" || { echo "conda not found at $CONDA_BASE (check config/paths_$MACHINE.sh)"; exit 1; }

SUMMARY=""
for model in $MODELS; do
    echo; echo "================ $model ================"
    case "$model" in
        totalseg)
            if conda env list | grep -q "^totalseg "; then
                conda activate totalseg && python models/totalseg_finetune/install_trainers.py
                ok=$?
            elif [ "$MACHINE" = "hpc" ]; then
                bash hpc/setup_env.sh; ok=$?
            else
                conda create -y -n totalseg -c conda-forge python=3.11 && conda activate totalseg \
                    && python -m pip install TotalSegmentator nibabel pandas \
                    && python models/totalseg_finetune/install_trainers.py
                ok=$?
            fi ;;
        universal) bash models/universal_model/setup.sh; ok=$? ;;
        sam2)      bash models/sam2/setup.sh;            ok=$? ;;
        medsam2)   bash models/medsam2/setup.sh;         ok=$? ;;
        *) echo "Unknown model: $model"; ok=1 ;;
    esac
    conda deactivate 2>/dev/null
    if [ "$ok" -eq 0 ]; then status="ready"; else status="FAILED - scroll up for the error"; fi
    SUMMARY="$SUMMARY  $model: $status
"
done

echo; echo "================ summary ================"
printf "%s" "$SUMMARY"
echo; echo "Use one with:  source $REPO/use_model.sh <model> $MACHINE"
