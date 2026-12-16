"""
Turn a dataset config (datasets/*.toml) into a manifest: one row per scan, with its
image path, label path (if any), patient and train/test split.

Every model script reads manifests, so this is the only place that needs to know how a
dataset is laid out on disk.

Usage:
    python data/make_manifest.py datasets/kits_ncct.toml
    python data/make_manifest.py datasets/kits_ncct.toml --out somewhere/else.csv

Default output: $KIDNEYSEG_WORK/manifests/<config name>.csv
Re-run it on every machine: the paths it writes are that machine's paths.
"""
import argparse
import sys
from pathlib import Path

# Let this script import the shared 'kidneyseg' code from the repo root, wherever it's run from
ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

from kidneyseg import paths                                          # noqa: E402
from kidneyseg.cases import (assign_splits, drop_mismatched_labels,  # noqa: E402
                             find_source_cases, load_dataset_config, write_manifest)


def parse_args():
    p = argparse.ArgumentParser(description='Build a manifest (case list) from a dataset config.')
    p.add_argument('config', help='Dataset config, e.g. datasets/kits_ncct.toml')
    p.add_argument('--out', help='Where to write the manifest (default: work folder)')
    return p.parse_args()


def main():
    args = parse_args()
    config = load_dataset_config(args.config)

    cases = []
    for source in config['sources']:
        found = find_source_cases(source, config['name'], config['include_noised'])
        n_labelled = sum(c['label'] is not None for c in found)
        print(f"  {source['name']}: {len(found)} scans, {n_labelled} with labels  ({source['images']})")
        cases += found
    if not cases:
        raise SystemExit('No scans found - check the paths in the config.')

    ids = [c['case_id'] for c in cases]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise SystemExit(f'Duplicate case IDs (give sources different names): {sorted(duplicates)[:5]}')

    cases = drop_mismatched_labels(cases)
    cases = assign_splits(cases, config['test_frac'], config['seed'], config['split'])

    out = Path(args.out) if args.out else paths.manifests_dir() / f"{config['name']}.csv"
    write_manifest(cases, out)

    for split in sorted({c['split'] for c in cases}):
        in_split = [c for c in cases if c['split'] == split]
        n_patients = len({c['patient'] for c in in_split})
        n_labelled = sum(c['label'] is not None for c in in_split)
        print(f'{split:6s}: {len(in_split)} scans, {n_patients} patients, {n_labelled} labelled')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
