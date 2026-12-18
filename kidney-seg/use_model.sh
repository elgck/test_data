# Switch this terminal to one model: its conda environment, its folder, and this machine's paths.
#
# SOURCE it (don't run it with bash), so the changes stay in your terminal:
#     source use_model.sh sam2            # on your Mac
#     source use_model.sh sam2 hpc        # on the HPC (interactive session)
#
# Models: totalseg, totalseg_ft, universal, sam2, medsam2, repo (= repo folder, totalseg env)
# Works from any folder, in zsh (Mac) or bash (HPC).
# If the repo isn't where KS_REPO below expects, set it first:  export KS_REPO=/path/to/kidney-seg

_ks_model="${1:-}"
_ks_machine="${2:-mac}"

if [ "$_ks_machine" = "hpc" ]; then
    KS_REPO="${KS_REPO:-$HOME/kidney-seg}"
else
    KS_REPO="${KS_REPO:-$HOME/Test-Data/Scripts/kidney-seg}"
fi

case "$_ks_model" in
    totalseg)    _ks_env=totalseg;  _ks_dir=models/totalseg_zeroshot ;;
    totalseg_ft) _ks_env=totalseg;  _ks_dir=models/totalseg_finetune ;;
    universal)   _ks_env=universal; _ks_dir=models/universal_model ;;
    sam2)        _ks_env=sam2;      _ks_dir=models/sam2 ;;
    medsam2)     _ks_env=medsam2;   _ks_dir=models/medsam2 ;;
    repo)        _ks_env=totalseg;  _ks_dir=. ;;
    *)
        echo "Usage: source use_model.sh <totalseg|totalseg_ft|universal|sam2|medsam2|repo> [mac|hpc]"
        return 1 2>/dev/null || exit 1 ;;
esac

if [ ! -f "$KS_REPO/config/paths_$_ks_machine.sh" ]; then
    echo "Repo not found at $KS_REPO - set it first:  export KS_REPO=/path/to/kidney-seg"
    return 1 2>/dev/null || exit 1
fi

# 1. This machine's paths (DATA, MODELS_DIR, KIDNEYSEG_WORK, nnUNet_*, CONDA_BASE)
. "$KS_REPO/config/paths_$_ks_machine.sh"

# 2. The model's environment
. "$CONDA_BASE/etc/profile.d/conda.sh"
if ! conda activate "$_ks_env" 2>/dev/null; then
    echo "No conda environment '$_ks_env' yet. Install it with:  bash $KS_REPO/install_envs.sh $_ks_machine $_ks_model"
    return 1 2>/dev/null || exit 1
fi

# 3. The model's folder
cd "$KS_REPO/$_ks_dir" || return 1 2>/dev/null

export KS_REPO
echo "Model:       $_ks_model"
echo "Environment: $_ks_env ($(python --version 2>&1))"
echo "Folder:      $(pwd)"
echo "Manifests:   $KIDNEYSEG_WORK/manifests/"
[ "$_ks_dir" != "." ] && echo "Try:         python predict.py --help"

unset _ks_model _ks_machine _ks_env _ks_dir
