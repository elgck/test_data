"""
Get a manifest's training scans ready for fine-tuning TotalSegmentator, in ONE command.

Runs, in order (the order that caused trouble when done by hand):
    1. json         write nnU-Net's dataset.json pointing at the ORIGINAL files (no copies)
    2. fingerprint  nnUNetv2_extract_fingerprint  (checks the data and measures it)
    3. plans        copy TotalSegmentator's network setup onto this dataset
    4. preprocess   nnUNetv2_preprocess  (nnU-Net's resampled copies, needed for training)

Usage:
    python models/totalseg_finetune/prepare.py --manifest $KIDNEYSEG_WORK/manifests/kits_ncct.csv --dataset-id 501
    ... --stop-after json        # just write dataset.json (quick check)

Uses the manifest's 'train' rows that have labels. Needs the nnUNet_* environment variables.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

from kidneyseg import paths                       # noqa: E402
from kidneyseg.cases import read_manifest         # noqa: E402
from kidneyseg.labels import KITS_LABELS          # noqa: E402

STEPS = ['json', 'fingerprint', 'plans', 'preprocess']


def parse_args():
    p = argparse.ArgumentParser(description='Prepare a manifest for TotalSegmentator fine-tuning.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--dataset-id', type=int, required=True, help='nnU-Net dataset number, e.g. 501')
    p.add_argument('--dataset-name', help='Default: the manifest file name')
    p.add_argument('--plans-name', default='nnUNetPlans_TotalSeg')
    p.add_argument('--totalseg-model', default=None,
                   help='TotalSegmentator model folder with plans.json (default: organs model)')
    p.add_argument('--num-processes', type=int, default=4, help='CPU workers for nnU-Net steps')
    p.add_argument('--stop-after', choices=STEPS, default='preprocess')
    return p.parse_args()


def run(command):
    """Run a terminal command from Python; stop if it fails."""
    print('$ ' + ' '.join(command), flush=True)
    subprocess.run(command, check=True)        # check=True: raise an error if the command fails


def dataset_folder_name(dataset_id, name, raw_dir):
    """'Dataset501_kits_ncct'. Refuses if another folder already uses this ID."""
    folder = f'Dataset{dataset_id:03d}_{name}'
    clashes = [p.name for p in raw_dir.glob(f'Dataset{dataset_id:03d}_*') if p.name != folder]
    if clashes:
        raise SystemExit(f'Dataset ID {dataset_id} is already used by {clashes}. '
                         f'Pick another --dataset-id, or delete that folder.')
    return folder


def write_dataset_json(raw_dataset_dir, name, train_cases):
    info = {
        'channel_names': {'0': 'CT'},          # 'CT' -> nnU-Net uses CT intensity normalisation
        'labels': KITS_LABELS,
        'numTraining': len(train_cases),
        'file_ending': '.nii.gz',
        'name': name,
        # The 'dataset' key lets nnU-Net read files from anywhere (no imagesTr/labelsTr copies)
        'dataset': {c['case_id']: {'images': [str(c['image'])], 'label': str(c['label'])}
                    for c in train_cases},
    }
    raw_dataset_dir.mkdir(parents=True, exist_ok=True)
    with open(raw_dataset_dir / 'dataset.json', 'w') as f:
        json.dump(info, f, indent=2)


def copy_totalseg_plans(model_dir, dataset_folder, plans_name, raw_dataset_dir, prep_dataset_dir):
    if not (model_dir / 'plans.json').exists():
        raise SystemExit(f'No plans.json in {model_dir}. Check: ls {model_dir.parent.parent}')
    with open(model_dir / 'plans.json') as f:
        plans = json.load(f)

    # Keep TotalSegmentator's network and preprocessing; label them as belonging to this dataset
    plans['dataset_name'] = dataset_folder
    plans['plans_name'] = plans_name
    for config in plans['configurations'].values():
        config['data_identifier'] = f"{plans_name}_{config.get('data_identifier', '3d_fullres')}"

    with open(prep_dataset_dir / f'{plans_name}.json', 'w') as f:
        json.dump(plans, f, indent=2)
    # nnU-Net preprocessing reads dataset.json from the preprocessed folder, not raw
    shutil.copy(raw_dataset_dir / 'dataset.json', prep_dataset_dir / 'dataset.json')


def main():
    args = parse_args()
    manifest = Path(args.manifest)
    name = re.sub(r'[^A-Za-z0-9_]', '_', args.dataset_name or manifest.stem)
    raw_dir, prep_dir = paths.nnunet_raw(), paths.nnunet_preprocessed()
    dataset_folder = dataset_folder_name(args.dataset_id, name, raw_dir)
    raw_dataset_dir, prep_dataset_dir = raw_dir / dataset_folder, prep_dir / dataset_folder
    last_step = STEPS.index(args.stop_after)

    # 1. dataset.json
    train_cases = read_manifest(manifest, split='train', labelled_only=True)
    if not train_cases:
        raise SystemExit('No labelled training scans in the manifest.')
    write_dataset_json(raw_dataset_dir, name, train_cases)
    shutil.copy(manifest, raw_dataset_dir / 'manifest.csv')      # record of what was used
    print(f'[1/4] dataset.json: {len(train_cases)} training scans -> {raw_dataset_dir}')
    if last_step == 0:
        return

    # 2. fingerprint (also checks every image/label pair)
    print('[2/4] fingerprint')
    run(['nnUNetv2_extract_fingerprint', '-d', str(args.dataset_id),
         '-np', str(args.num_processes), '--verify_dataset_integrity'])
    if last_step == 1:
        return

    # 3. TotalSegmentator plans
    model_dir = Path(args.totalseg_model) if args.totalseg_model else paths.totalseg_organs_model()
    copy_totalseg_plans(model_dir, dataset_folder, args.plans_name, raw_dataset_dir, prep_dataset_dir)
    print(f'[3/4] plans: {args.plans_name} (from {model_dir.parent.name})')
    if last_step == 2:
        return

    # 4. preprocess
    print('[4/4] preprocess')
    run(['nnUNetv2_preprocess', '-d', str(args.dataset_id), '-plans_name', args.plans_name,
         '-c', '3d_fullres', '-np', str(args.num_processes)])
    print(f'\nReady to train dataset {args.dataset_id} ({dataset_folder}) with plans {args.plans_name}')


if __name__ == '__main__':
    main()
