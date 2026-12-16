"""
Run TotalSegmentator as it comes (zero-shot) on the scans in a manifest, and save one
label map per scan (TotalSegmentator numbering: 2/3 kidney R/L, 23/24 kidney cyst L/R).

Usage:
    python models/totalseg_zeroshot/predict.py --manifest <manifest.csv>             # test split
    python models/totalseg_zeroshot/predict.py --manifest <manifest.csv> --split all
    ... --fast          # 3 mm model: much quicker, less accurate
    ... --all-classes   # every TotalSegmentator class, not just kidneys + cysts
    ... --dry-run       # list what would be predicted

Default output: $KIDNEYSEG_WORK/predictions/totalseg_zeroshot/<manifest name>/
Scans that already have a prediction are skipped, so an interrupted run can be restarted.
"""
import argparse
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

import nibabel as nib                                    # noqa: E402

from kidneyseg import paths                              # noqa: E402
from kidneyseg.cases import pending, read_manifest       # noqa: E402
from kidneyseg.device import pick_device                 # noqa: E402
from kidneyseg.labels import TOTALSEG_KIDNEY_CLASSES     # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description='Zero-shot TotalSegmentator predictions.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--split', default='test', help="'test', 'train' or 'all'")
    p.add_argument('--include-noised', action='store_true')
    p.add_argument('--fast', action='store_true')
    p.add_argument('--all-classes', action='store_true')
    p.add_argument('--out-dir')
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    manifest = Path(args.manifest)
    cases = read_manifest(manifest, split=args.split, include_noised=args.include_noised)
    out_dir = Path(args.out_dir) if args.out_dir else paths.predictions_dir() / 'totalseg_zeroshot' / manifest.stem
    todo = pending(cases, out_dir, args.overwrite)
    print(f'{len(cases)} scans in split "{args.split}", {len(todo)} to predict -> {out_dir}')
    if args.dry_run or not todo:
        for case in todo:
            print(f"  {case['case_id']}  <- {case['image']}")
        return

    from totalsegmentator.python_api import totalsegmentator
    device = pick_device(args.device)
    ts_device = 'gpu' if device == 'cuda' else device        # TotalSegmentator calls CUDA 'gpu'
    roi = None if args.all_classes else TOTALSEG_KIDNEY_CLASSES

    out_dir.mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {case['case_id']}", flush=True)
        try:
            seg = totalsegmentator(nib.load(case['image']), task='total', roi_subset=roi,
                                   fast=args.fast, device=ts_device, quiet=True)
            nib.save(seg, out_dir / f"{case['case_id']}.nii.gz")
        except Exception as e:                   # one bad scan shouldn't stop the rest
            print(f'  FAILED: {e}')
    print(f'Done -> {out_dir}')


if __name__ == '__main__':      # needed: TotalSegmentator starts worker processes
    main()
