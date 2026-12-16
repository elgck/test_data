"""
Score saved predictions against the manifest's labels (for later - not needed to run models).

Usage:
    python analysis/score.py --manifest <manifest.csv> --predictions <prediction folder> --scheme totalseg
    python analysis/score.py --manifest <manifest.csv> --predictions <prediction folder> --scheme kits

--scheme says which label numbers the PREDICTIONS use:
    totalseg   zero-shot TotalSegmentator (2/3 kidney, 23/24 cyst, no tumour class)
    kits       fine-tuned model (1 kidney, 2 tumour, 3 cyst)
Labels (ground truth) are always KiTS numbering. Scans without labels get volumes only.
Writes <predictions>/scores.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

import nibabel as nib                                     # noqa: E402
import numpy as np                                        # noqa: E402

from kidneyseg.cases import read_manifest                 # noqa: E402
from kidneyseg.labels import KITS_LABELS, TOTALSEG_LABELS  # noqa: E402

NAN = float('nan')


def parse_args():
    p = argparse.ArgumentParser(description='Score predictions against labels.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--predictions', required=True)
    p.add_argument('--scheme', choices=['totalseg', 'kits'], required=True)
    p.add_argument('--split', default='all')
    return p.parse_args()


def structures(pred, scheme):
    """Either model's label numbers -> the same three yes/no masks."""
    if scheme == 'totalseg':
        return {'kidney': np.isin(pred, [TOTALSEG_LABELS['kidney_right'], TOTALSEG_LABELS['kidney_left']]),
                'tumour': None,
                'cyst': np.isin(pred, [TOTALSEG_LABELS['kidney_cyst_left'], TOTALSEG_LABELS['kidney_cyst_right']])}
    return {'kidney': pred == KITS_LABELS['kidney'], 'tumour': pred == KITS_LABELS['tumor'],
            'cyst': pred == KITS_LABELS['cyst']}


def dice(pred_mask, true_mask):
    """Overlap 0-1. NaN when the structure isn't in the label (see the volume columns instead)."""
    if pred_mask is None or not true_mask.any():
        return NAN
    return 2 * (pred_mask & true_mask).sum() / (pred_mask.sum() + true_mask.sum())


def share(mask, where):
    return mask[where].mean() if where.any() else NAN


def score_case(case, pred_path, scheme):
    pred_img = nib.load(pred_path)
    pred = np.rint(np.asarray(pred_img.dataobj)).astype(np.int16)
    voxel_ml = float(np.prod(pred_img.header.get_zooms()[:3])) / 1000.0
    s = structures(pred, scheme)
    whole = s['kidney'] | s['cyst'] | (s['tumour'] if s['tumour'] is not None else False)

    row = {'case_id': case['case_id'],
           'pred_kidney_ml': s['kidney'].sum() * voxel_ml,
           'pred_tumour_ml': s['tumour'].sum() * voxel_ml if s['tumour'] is not None else NAN,
           'pred_cyst_ml': s['cyst'].sum() * voxel_ml}
    if case['label'] is None:
        return row

    truth = np.rint(np.asarray(nib.load(case['label']).dataobj)).astype(np.int16)
    if truth.shape != pred.shape:
        row['note'] = f'shape mismatch {pred.shape} vs {truth.shape}'
        return row
    tumour = truth == KITS_LABELS['tumor']
    row.update({
        'dice_whole_organ': dice(whole, truth > 0),
        'dice_kidney': dice(s['kidney'], truth == KITS_LABELS['kidney']),
        'dice_tumour': dice(s['tumour'], tumour),
        'dice_cyst': dice(s['cyst'], truth == KITS_LABELS['cyst']),
        'tumour_called_kidney': share(s['kidney'], tumour),
        'tumour_called_cyst': share(s['cyst'], tumour),      # labelled benign: the dangerous miss
        'tumour_missed': share(~whole, tumour),
        'true_tumour_ml': tumour.sum() * voxel_ml,
    })
    return row


def main():
    args = parse_args()
    pred_dir = Path(args.predictions)
    rows = []
    for case in read_manifest(args.manifest, split=args.split):
        pred_path = pred_dir / f"{case['case_id']}.nii.gz"
        if not pred_path.exists():
            continue
        try:
            rows.append(score_case(case, pred_path, args.scheme))
        except Exception as e:
            rows.append({'case_id': case['case_id'], 'note': f'error: {e}'})
    if not rows:
        raise SystemExit(f'No predictions in {pred_dir} match the manifest.')

    columns = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    out = pred_dir / 'scores.csv'
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows([{k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                           for k, v in r.items()} for r in rows])

    print(f'{len(rows)} scans scored -> {out}')
    for col in columns:
        values = [r[col] for r in rows if isinstance(r.get(col), (float, np.floating))]
        if col.startswith(('dice', 'tumour_')) and values and not np.all(np.isnan(values)):
            print(f'  mean {col:22s} {np.nanmean(values):.3f}  (n={int(np.sum(~np.isnan(values)))})')


if __name__ == '__main__':
    main()
