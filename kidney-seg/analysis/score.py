"""
Score saved predictions against the manifest's labels.

Usage:
    python analysis/score.py --manifest <manifest.csv> --predictions <prediction folder> --scheme kits
    python analysis/score.py --manifest <manifest.csv> --predictions <prediction folder> --scheme totalseg

--scheme says which label numbers the PREDICTIONS use:
    totalseg   zero-shot TotalSegmentator (2/3 kidney, 23/24 cyst, no tumour class)
    kits       everything else in this repo (1 kidney, 2 tumour, 3 cyst)
Labels (ground truth) are always KiTS numbering. Scans without labels get volumes only.
Writes <predictions>/scores.csv. To compare all models at once, use analysis/compare.py.
"""
import argparse
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

from kidneyseg.cases import read_manifest                          # noqa: E402
from kidneyseg.scoring import score_folder, summarise, write_rows  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description='Score predictions against labels.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--predictions', required=True)
    p.add_argument('--scheme', choices=['totalseg', 'kits'], required=True)
    p.add_argument('--split', default='all')
    return p.parse_args()


def main():
    args = parse_args()
    pred_dir = Path(args.predictions)
    rows = score_folder(read_manifest(args.manifest, split=args.split), pred_dir, args.scheme)
    if not rows:
        raise SystemExit(f'No predictions in {pred_dir} match the manifest.')
    columns = write_rows(rows, pred_dir / 'scores.csv')
    print(f'{len(rows)} scans scored -> {pred_dir / "scores.csv"}')
    for col, (mean, n) in summarise(rows, columns).items():
        print(f'  mean {col:22s} {mean:.3f}  (n={n})')


if __name__ == '__main__':
    main()
