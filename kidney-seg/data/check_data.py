"""
Check the scans in a manifest open, and show their size, spacing and orientation.

Usage:
    python data/check_data.py $KIDNEYSEG_WORK/manifests/kits_ncct.csv
    python data/check_data.py <manifest> --labels     # also check label values (slower: reads labels)

Problems are listed at the end, so you can spot bad files before training.
"""
import argparse
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

import nibabel as nib                                  # noqa: E402
import numpy as np                                     # noqa: E402

from kidneyseg.cases import read_manifest              # noqa: E402
from kidneyseg.labels import KITS_LABELS               # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description='Check the scans listed in a manifest.')
    p.add_argument('manifest')
    p.add_argument('--split', default='all', help="Only this split ('train', 'test', 'all')")
    p.add_argument('--labels', action='store_true', help='Also check label values are 0-3')
    return p.parse_args()


def describe(path):
    img = nib.load(path)                                       # header only: fast
    spacing = tuple(round(float(z), 2) for z in img.header.get_zooms()[:3])
    orientation = ''.join(nib.aff2axcodes(img.affine))         # e.g. 'LPS', 'RAS'
    return img.shape, spacing, orientation


def main():
    args = parse_args()
    cases = read_manifest(args.manifest, split=args.split)
    problems = []

    for case in cases:
        try:
            shape, spacing, orientation = describe(case['image'])
            line = f"{case['case_id']:40s} {str(shape):18s} spacing={spacing} {orientation}"
            if case['label'] is not None:
                label_shape, _, label_orientation = describe(case['label'])
                if label_shape != shape or label_orientation != orientation:
                    problems.append(f"{case['case_id']}: label {label_shape} {label_orientation} "
                                    f"vs image {shape} {orientation}")
                if args.labels:
                    values = {int(v) for v in np.unique(np.asarray(nib.load(case['label']).dataobj))}
                    unexpected = values - set(KITS_LABELS.values())
                    if unexpected:
                        problems.append(f"{case['case_id']}: unexpected label values {sorted(unexpected)}")
                    line += f'  labels={sorted(values)}'
            else:
                line += '  (no label)'
            print(line)
        except Exception as e:
            problems.append(f"{case['case_id']}: cannot read ({e})")

    print(f'\n{len(cases)} scans checked, {len(problems)} problems')
    for problem in problems:
        print('  ' + problem)


if __name__ == '__main__':
    main()
