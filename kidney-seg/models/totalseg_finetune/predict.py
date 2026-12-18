"""
Run a fine-tuned model on the scans in a manifest and save one label map per scan
(0 background, 1 kidney, 2 tumour, 3 cyst).

Usage:
    python models/totalseg_finetune/predict.py --manifest <manifest.csv> --dataset-id 501
    python models/totalseg_finetune/predict.py --manifest <...> --dataset-id 501 --folds 0 1   # specific folds
    python models/totalseg_finetune/predict.py --manifest <...> --model-dir /path/to/trained/model
    ... --dry-run      # list what would be predicted, without loading the model

The manifest can be a different dataset from the one trained on (e.g. cancerverse).
Default output: $KIDNEYSEG_WORK/predictions/totalseg_ft_<dataset id>/<manifest name>/
Scans that already have a prediction are skipped, so an interrupted run can be restarted.
"""
import argparse
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

from kidneyseg import paths                         # noqa: E402
from kidneyseg.cases import pending, read_manifest  # noqa: E402
from kidneyseg.device import pick_device            # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description='Predict with a fine-tuned nnU-Net model.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--split', default='test', help="'test', 'train' or 'all'")
    p.add_argument('--include-noised', action='store_true')
    p.add_argument('--dataset-id', type=int, help='Find the model in $nnUNet_results by dataset ID')
    p.add_argument('--trainer', default='nnUNetTrainer_TotalSegHead')
    p.add_argument('--plans-name', default='nnUNetPlans_TotalSeg')
    p.add_argument('--model-dir', help='Or give the trained model folder directly')
    p.add_argument('--folds', nargs='+', type=int, help='Default: every fold that finished training. '
                   'Several folds are averaged')
    p.add_argument('--checkpoint', default='checkpoint_final.pth')
    p.add_argument('--out-dir')
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if not (args.model_dir or args.dataset_id):
        p.error('give --dataset-id or --model-dir')
    return args


def find_model_dir(args):
    if args.model_dir:
        return Path(args.model_dir).expanduser()
    pattern = f'Dataset{args.dataset_id:03d}_*/{args.trainer}__{args.plans_name}__3d_fullres'
    matches = sorted(paths.nnunet_results().glob(pattern))
    if not matches:
        raise SystemExit(f'No trained model matching {paths.nnunet_results()}/{pattern}')
    return matches[0]


def main():
    args = parse_args()
    model_dir = find_model_dir(args)
    if not args.folds:
        args.folds = sorted(int(p.parent.name.split('_')[1]) for p in model_dir.glob(f'fold_*/{args.checkpoint}'))
        if not args.folds:
            raise SystemExit(f'No finished folds in {model_dir}')
    for fold in args.folds:
        if not (model_dir / f'fold_{fold}' / args.checkpoint).exists():
            raise SystemExit(f'Missing {model_dir}/fold_{fold}/{args.checkpoint} - has that fold finished?')

    manifest = Path(args.manifest)
    cases = read_manifest(manifest, split=args.split, include_noised=args.include_noised)
    tag = f'totalseg_ft_{args.dataset_id}' if args.dataset_id else f'totalseg_ft_{model_dir.parent.name}'
    out_dir = Path(args.out_dir) if args.out_dir else paths.predictions_dir() / tag / manifest.stem
    todo = pending(cases, out_dir, args.overwrite)
    print(f'Model: {model_dir} (folds {args.folds})')
    print(f'{len(cases)} scans in split "{args.split}", {len(todo)} to predict -> {out_dir}')
    if args.dry_run or not todo:
        for case in todo:
            print(f"  {case['case_id']}  <- {case['image']}")
        return

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    out_dir.mkdir(parents=True, exist_ok=True)
    predictor = nnUNetPredictor(device=torch.device(pick_device(args.device)), verbose=False)
    predictor.initialize_from_trained_model_folder(str(model_dir), use_folds=tuple(args.folds),
                                                   checkpoint_name=args.checkpoint)
    predictor.predict_from_files(
        [[str(c['image'])] for c in todo],            # one list of channels per scan (CT only)
        [str(out_dir / c['case_id']) for c in todo],   # output names WITHOUT .nii.gz
        save_probabilities=False, overwrite=True,
        num_processes_preprocessing=2, num_processes_segmentation_export=2)
    print(f'Done: {len(todo)} predictions in {out_dir}')


if __name__ == '__main__':      # needed: nnU-Net starts worker processes
    main()
