"""
Score EVERY model's predictions for one manifest and put them side by side.

Usage:
    python analysis/compare.py --manifest $KIDNEYSEG_WORK/manifests/kits_ncct.csv
    python analysis/compare.py --manifest <...> --split test

Looks in $KIDNEYSEG_WORK/predictions/<model>/<manifest name>/ for every model, scores each
(scores.csv inside each folder), and writes one summary table:
    $KIDNEYSEG_WORK/comparisons/<manifest name>_<split>.csv
TotalSegmentator zero-shot folders are scored with its own label numbers; all others use KiTS.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

from kidneyseg import paths                                         # noqa: E402
from kidneyseg.cases import read_manifest                           # noqa: E402
from kidneyseg.scoring import score_folder, summarise, write_rows   # noqa: E402

COLUMNS = ['dice_whole_organ', 'dice_kidney', 'dice_tumour', 'dice_cyst',
           'tumour_called_kidney', 'tumour_called_cyst', 'tumour_missed']


def parse_args():
    p = argparse.ArgumentParser(description='Compare all models on one manifest.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--split', default='test')
    return p.parse_args()


def main():
    args = parse_args()
    manifest = Path(args.manifest)
    cases = read_manifest(manifest, split=args.split)
    table = []
    for model_dir in sorted(paths.predictions_dir().iterdir()):
        pred_dir = model_dir / manifest.stem
        if not pred_dir.is_dir():
            continue
        scheme = 'totalseg' if model_dir.name == 'totalseg_zeroshot' else 'kits'
        rows = score_folder(cases, pred_dir, scheme)
        if not rows:
            continue
        write_rows(rows, pred_dir / 'scores.csv')
        summary = summarise(rows)
        table.append({'model': model_dir.name, 'n_scans': len(rows),
                      **{col: round(summary[col][0], 3) if col in summary else '' for col in COLUMNS}})
    if not table:
        raise SystemExit(f'No predictions found for {manifest.stem} in {paths.predictions_dir()}')

    out = paths.work_dir() / 'comparisons' / f'{manifest.stem}_{args.split}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'n_scans'] + COLUMNS)
        writer.writeheader()
        writer.writerows(table)

    short = {c: c.replace('dice_', '').replace('tumour_called_', 'tum->').replace('tumour_', 'tum_')
             for c in COLUMNS}                       # compact headers for the terminal
    print(f"{'model':32s} {'n':>3s} " + ' '.join(f'{short[c]:>11s}' for c in COLUMNS))
    for row in table:
        print(f"{row['model']:32s} {row['n_scans']:>3d} "
              + ' '.join(f"{row[c] if row[c] != '' else '-':>11}" for c in COLUMNS))
    print("(dice_* = overlap; tum->kidney / tum->cyst / tum_missed = where real tumour voxels went)")
    print(f'\nWrote {out}')


if __name__ == '__main__':
    main()
