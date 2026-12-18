"""Scoring helpers shared by analysis/score.py and analysis/compare.py."""
import csv
from pathlib import Path

import nibabel as nib
import numpy as np

from kidneyseg.labels import KITS_LABELS, TOTALSEG_LABELS

NAN = float('nan')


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


def score_folder(cases, pred_dir, scheme):
    """Score every prediction in pred_dir that matches a manifest case. Returns a list of rows."""
    rows = []
    for case in cases:
        pred_path = Path(pred_dir) / f"{case['case_id']}.nii.gz"
        if not pred_path.exists():
            continue
        try:
            rows.append(score_case(case, pred_path, scheme))
        except Exception as e:
            rows.append({'case_id': case['case_id'], 'note': f'error: {e}'})
    return rows


def write_rows(rows, path):
    columns = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows([{k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                           for k, v in r.items()} for r in rows])
    return columns


def summarise(rows, columns=None):
    """Mean of every dice_* / tumour_* column (ignoring NaN), with counts."""
    columns = columns or sorted({k for r in rows for k in r})
    summary = {}
    for col in columns:
        if not col.startswith(('dice', 'tumour_')):
            continue
        values = [float(r[col]) for r in rows if isinstance(r.get(col), (float, np.floating))]
        values = [v for v in values if not np.isnan(v)]
        if values:
            summary[col] = (float(np.mean(values)), len(values))
    return summary
