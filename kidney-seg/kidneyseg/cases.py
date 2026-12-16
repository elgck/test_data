"""
Dataset configs and manifests - the single route every scan takes into every model.

    datasets/<name>.toml  --(data/make_manifest.py)-->  <work>/manifests/<name>.csv  -->  models

A dataset config (.toml) says WHERE the scans are and how to read them.
A manifest (.csv) lists every scan, one row each, with these columns:

    case_id   unique name, used for nnU-Net and prediction file names
    dataset   the config's name
    source    which [[sources]] block the scan came from
    patient   patient ID (keeps a patient's scans on the same side of the split)
    split     train / test
    noised    True for *_noised scans
    image     absolute path to the CT
    label     absolute path to its annotation, or empty
"""
import csv
import os
import random
import re
import tomllib
from pathlib import Path

import nibabel as nib

MANIFEST_COLUMNS = ['case_id', 'dataset', 'source', 'patient', 'split', 'noised', 'image', 'label']
DEFAULT_PATIENT_REGEX = r'\d{5}'        # KiTS-00042 / case_00042 -> 00042


# --------------------------------------------------------------------------- dataset configs --
def expand_path(text, config_path):
    """'${DATA}/KiTS' -> '/Users/you/Test-Data/KiTS'. Stops if a variable isn't set."""
    expanded = os.path.expandvars(os.path.expanduser(text))
    if '$' in expanded:
        raise SystemExit(f'{config_path}: "{text}" uses an environment variable that is not set.\n'
                         f'Run: source config/paths_mac.sh  (or paths_hpc.sh)')
    return Path(expanded)


def load_dataset_config(config_path):
    """Read a datasets/*.toml file into a dict, with paths expanded and defaults filled in."""
    config_path = Path(config_path)
    with open(config_path, 'rb') as f:        # tomllib needs the file opened in binary mode
        config = tomllib.load(f)

    config.setdefault('name', config_path.stem)
    config.setdefault('include_noised', False)
    config.setdefault('test_frac', 0.0)
    config.setdefault('seed', 13)
    config.setdefault('split', None)          # e.g. "test": put every scan in that split
    if not config.get('sources'):
        raise SystemExit(f'{config_path}: needs at least one [[sources]] block')

    for source in config['sources']:
        if 'name' not in source or 'images' not in source:
            raise SystemExit(f'{config_path}: every [[sources]] block needs name and images')
        source['images'] = expand_path(source['images'], config_path)
        source['labels'] = expand_path(source['labels'], config_path) if source.get('labels') else None
        source.setdefault('recursive', False)
        source.setdefault('exclude', [])
        source.setdefault('patient_regex', DEFAULT_PATIENT_REGEX)
    return config


# ------------------------------------------------------------------------------ finding scans --
def find_source_cases(source, dataset_name, include_noised):
    """Every .nii.gz in one source folder, paired with a label of the same relative path."""
    images_dir = source['images']
    if not images_dir.is_dir():
        raise SystemExit(f'Images folder not found: {images_dir}')

    pattern = '**/*.nii.gz' if source['recursive'] else '*.nii.gz'
    cases = []
    for image in sorted(images_dir.glob(pattern)):
        relative = image.relative_to(images_dir)
        if any(word in relative.parts for word in source['exclude']):
            continue
        noised = '_noised' in image.name
        if noised and not include_noised:
            continue

        # Unique, file-name-safe ID from the relative path: CV_00000237/ct.nii.gz -> CV_00000237_ct
        stem = str(relative).removesuffix('.nii.gz').replace(os.sep, '_')
        match = re.search(source['patient_regex'], image.name) or re.search(source['patient_regex'], str(relative))
        label = None
        if source['labels'] is not None:
            candidate = source['labels'] / relative
            label = candidate if candidate.exists() else None

        cases.append({
            'case_id': f"{source['name']}_{stem}",
            'dataset': dataset_name,
            'source': source['name'],
            'patient': match.group() if match else stem,   # no match: each scan is its own patient
            'split': '',
            'noised': noised,
            'image': image.resolve(),
            'label': label.resolve() if label else None,
        })
    return cases


def assign_splits(cases, test_frac, seed, fixed_split=None):
    """Give each scan a split. Whole patients go to one side; noised scans never go to test."""
    if fixed_split:
        for case in cases:
            case['split'] = fixed_split
        return cases

    patients = sorted({case['patient'] for case in cases})
    random.Random(seed).shuffle(patients)          # same seed -> same shuffle -> same split
    n_test = 0 if test_frac <= 0 else max(1, round(len(patients) * test_frac))
    test_patients = set(patients[:n_test])

    kept = []
    for case in cases:
        case['split'] = 'test' if case['patient'] in test_patients else 'train'
        if not (case['split'] == 'test' and case['noised']):
            kept.append(case)
    return kept


def drop_mismatched_labels(cases):
    """Unpair a label whose size differs from its image (reads headers only, so it's quick)."""
    for case in cases:
        if case['label'] is None:
            continue
        image_shape = nib.load(case['image']).shape
        label_shape = nib.load(case['label']).shape
        if image_shape != label_shape:
            print(f"  label size mismatch, label ignored: {case['case_id']} {image_shape} vs {label_shape}")
            case['label'] = None
    return cases


# ---------------------------------------------------------------------------------- manifests --
def write_manifest(cases, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for case in cases:
            writer.writerow({k: ('' if case[k] is None else case[k]) for k in MANIFEST_COLUMNS})


def read_manifest(path, split='all', labelled_only=False, include_noised=True):
    """Manifest rows as dicts, filtered. Paths come back as Path objects (label may be None)."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f'Manifest not found: {path}\nMake it with: python data/make_manifest.py <config>')
    with open(path) as f:
        rows = list(csv.DictReader(f))        # each row -> dict keyed by the header

    cases = []
    for row in rows:
        row['noised'] = row['noised'] == 'True'
        row['image'] = Path(row['image'])
        row['label'] = Path(row['label']) if row['label'] else None
        if split != 'all' and row['split'] != split:
            continue
        if labelled_only and row['label'] is None:
            continue
        if row['noised'] and not include_noised:
            continue
        cases.append(row)
    return cases


def pending(cases, out_dir, overwrite=False):
    """Cases without a prediction file in out_dir yet (so interrupted runs can resume)."""
    if overwrite:
        return list(cases)
    return [c for c in cases if not (Path(out_dir) / f"{c['case_id']}.nii.gz").exists()]
