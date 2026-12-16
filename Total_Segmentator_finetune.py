'''Data needs to be formatted for finetuning:

nnUnet/dataset/
├── imagesTr/   KiTS-00000_0000.nii.gz, ...   (the _0000 suffix = channel 0, CT)
├── labelsTr/   KiTS-00000.nii.gz, ...        (integer labels, same shape as images)
└── dataset.

Don't want a copy of data as that is a waste of space so reformat within pipeline
'''

# generate JSON document for file stuff

import argparse
import csv
import json
import random
import os
import re
from pathlib import Path
import nibabel as nib


# script_dir = Path(__file__).resolve().parent
# test_data_dir = script_dir.parent
# KiTS_dir = test_data_dir / 'KiTS'

# #generate nnunet folder:

# nnUnet_raw = Path.home() / 'nnUnet' / 'raw'
# dataset_ID = 501
# dataset_name = 'KidneyNCCT'

# sources = {'NCCT': KiTS_dir / 'Paired' / 'NCCT',
#            # 'CECTpaired': KiTS_dir / 'paired' / 'CECT',
#            # 'CECTonly': KiTS_dir / 'CECT_only' / 'CECT',
#            }

# include_noised = True
# Test_frac = 0.2 #for train test split
# seed = 13 #initization - is that the word?
labels = {'background': 0, 'kidney': 1, 'tumor': 2, 'cyst': 3}


def parse_args(): #to allow script to work with data anywhere (hopefully)
    p = argparse.ArgumentParser(description= 'Write nnU-net dataset.json pointing at original files.')
    p.add_argument('--source', action = 'append', required= True, metavar='name-folder', help='Data folder to include; repeat for several (e.g. NCCT = ... CECT = ...)')
    p.add_argument('--images-subdir', default='Images', help='Images folder inside each source')
    p.add_argument('--annotations-subdir', default='Annotations', help='Labels/annotations folder inside each source')
    p.add_argument('--dataset-id', type=int, required=True, help='nnU-Net dataset number, e.g. 501')
    p.add_argument('--dataset-name', required=True, help='Short name, e.g. KidneyNCCT')
    p.add_argument('--test-frac', type=float, default=0.2, help='Share of PATIENTS held out for testing (0 = train on everything)')
    p.add_argument('--seed', type=int, default=13, help='Random seed: same seed = same split')
    p.add_argument('--no-noised', action='store_true', help='Leave out *_noised scans')
    p.add_argument('--nnunet-raw', default=os.environ.get('nnUNet_raw', str(Path.home() / 'nnUnet' / 'raw')),
                   help='nnU-Net raw folder (default: $nnUNet_raw)')
    return p.parse_args()

def parse_sources(source_args):
    """['NCCT=/a/b', 'CECT=/c/d'] -> {'NCCT': Path('/a/b'), 'CECT': Path('/c/d')}"""
    sources = {}
    for item in source_args:
        name, _, folder = item.partition('=')
        if not folder:
            raise SystemExit(f'--source must look like NAME=FOLDER, got: {item}')
        sources[name] = Path(folder).expanduser().resolve()
    return sources


#functions for matching data:

def get_img_ID(filename):
    #handles noised versions so they match with their annotations
    match = re.search(r"\d{5}", filename)
    return match.group() if match else None

def find_cases(sources, images_subdir, annotations_subdir, include_noised):
    #pairs image and annotation
    cases = []
    for source_name, folder in sources.items(): #only one file being used currently, rest are hashed out but would loop through
        image_dir = folder / images_subdir
        if not image_dir.is_dir():
            raise SystemExit(f'Image not found : {image_dir}')
        
        for img_path in sorted((image_dir.glob('*.nii.gz')):
            
            
            annotation_path = folder / labels_subdir / img_path.name #path to matching annotation
            if not annotation_path.exists():
                print(f'no annotation - {img_path.name}')
                continue
            is_noised = '_noised' in img_path.name
            if is_noised and not include_noised: 
                continue

            patient = get_img_ID(img_path.name)
            if patient is None:
                print(f'no patient no. found, skipped - {img_path.name}')
                continue 
                
            cases.append({'case_name': f'{source_name}_{patient}' + ('_noised' if is_noised else ''),
                          'patient': patient,
                          'noised' : is_noised,
                          'image' : img_path.resolve(),
                          'label': annotation_path.resolve(),
            })
    
    return cases


#split complete patients (e.g. ones with both CECT and NCCT or noised and not) into same set
def split_patients(cases, test_frac, seed): 
    patients = sorted({case['patient'] for case in cases})
    random.Random(seed).shuffle(patients) # randomly smaple but keep entire patient sets together.
    #test split: (else part of train set)

    n_test_patients = 0 if test_frac <= 0 else max(1, round(len(patients) * test_frac))
    test_patients = set(patients[:n_test_patients])
    kept = []

    for case in cases:
        case['split'] = 'test' if case ['patient'] in test_patients else 'train'
        if not (case['split'] == 'test' and case['noised']): # get rid of noised scans - for now
            kept.append(case)

    return kept


'check immage and annotation match - same as data check'
def check_shape(case):
    img_shape = nib.load(case['image']).shape
    label_shape = nib.load(case['label']).shape
    if img_shape != label_shape:
        print(f"Skip {case['case_name']} Image Mismatch")
        return False
    return True


# for total seg finetuning to work there needs to be a JSON file with the key and file paths.

def write_JSON(dataset_dir, train_cases):
    info = {
        'channel_names': {'0': 'CT'},
        'labels' : labels,
        'numTraining' : len(train_cases),
        'file_ending' : '.nii.gz',
        'name': dataset_name,
        'dataset': { 
            case['case_name']: {'images': [str(case['image'])], 'label' : str(case['label'])}
            for case in train_cases
        },
    }
    with open(dataset_dir / 'dataset.json', 'w') as f:
        json.dump(info,f, indent =2)



def write_split(dataset_dir, cases):
    #record of datsets in split:
    with open(dataset_dir / 'split.csv', 'w', newline = '') as f:
        writer = csv.writer(f)
        writer.writerow(["case_name", "patient", "split", "noised", "image", "label"])
        for c in cases:
            writer.writerow([c["case_name"], c["patient"], c["split"], c["noised"], c["image"], c["label"]])



def main():
    args = parse_args()
    sources = parse_sources(args.source)

    dataset_dir = Path(args.nnunet_raw).expanduser() / f'Dataset{args.dataset_id:03d}_{args.dataset_name}'
    dataset_dir.mkdir(parents=True, exist_ok=True)

    cases = find_cases(sources, args.images_subdir, args.labels_subdir, not args.no_noised)
    cases = split_patients(cases, args.test_frac, args.seed)
    cases = [c for c in cases if check_shape(c)]
    train_cases = [c for c in cases if c['split'] == 'train']

    write_JSON(dataset_dir, args.dataset_name, train_cases)
    write_split(dataset_dir, cases)

    n_test = len(cases) - len(train_cases)
    print(f'{len(train_cases)} training scans, {n_test} test scans')
    print(f'Wrote {dataset_dir}/dataset.json and split.csv')



if __name__ == "__main__":
    main()




