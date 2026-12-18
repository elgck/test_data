# kidney-seg

Kidney CT segmentation: TotalSegmentator, the CLIP-Driven Universal Model, SAM2 and MedSAM2,
each zero-shot (published weights) and fine-tuned on KiTS, compared on the same scans.
Full instructions: **docs/HPC_GUIDE.txt**

## How data flows

```
datasets/<name>.toml           WHERE a dataset is and how to read it (uses ${DATA})
        |  data/make_manifest.py
        v
<work>/manifests/<name>.csv    one row per scan: image, label, patient, train/test
        |
        +--> models/<model>/predict.py        -> predictions/<model>/<dataset>/  (zero-shot or fine-tuned)
        +--> models/<model>/finetune.py       -> finetuned/<model>/model.pt
        +--> analysis/compare.py              -> one table, every model
```

Machine-specific locations live only in `config/paths_mac.sh` / `config/paths_hpc.sh`.
New dataset = new `.toml`. New model = new folder in `models/` that reads a manifest.

## Layout

```
config/       paths for each machine (source one of these first)
datasets/     dataset configs (.toml)
kidneyseg/    shared code: paths, manifests, labels
data/         make_manifest.py, check_data.py
models/       one folder per model, each with its own conda env (setup.sh)
  totalseg_zeroshot/   predict.py
  totalseg_finetune/   prepare.py, predict.py, install_trainers.py, trainers/, make_cpu_checkpoint.py
  universal_model/     setup.sh, predict.py, finetune.py
  sam2/                setup.sh, predict.py, finetune.py
  medsam2/             setup.sh, predict.py, finetune.py
analysis/     score.py, compare.py
hpc/          setup_env.sh, activate.sh, prepare / train / finetune / predict .sbatch jobs
docs/         HPC_GUIDE.txt
logs/         Slurm job logs
```

## Quick start (laptop)

```bash
conda activate totalseg
source config/paths_mac.sh
python data/make_manifest.py datasets/kits_ncct.toml
python models/totalseg_zeroshot/predict.py --manifest $KIDNEYSEG_WORK/manifests/kits_ncct.csv
```

Data, weights and predictions are never committed (see `.gitignore`).
