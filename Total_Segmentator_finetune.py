'''Data needs to be formatted for finetuning:

nnUnet/dataset/
├── imagesTr/   KiTS-00000_0000.nii.gz, ...   (the _0000 suffix = channel 0, CT)
├── labelsTr/   KiTS-00000.nii.gz, ...        (integer labels, same shape as images)
└── dataset.

Don't want a copy of data as that is a waste of space so reformat within pipeline
'''

# generate JSON document for file stuff

import csv
import json
import random
import re
from pathlib import Path
import nibabel as nib


script_dir = Path(__file__).resolve().parent
test_data_dir = script_dir.parent
KiTS_dir = test_data_dir / 'KiTS'

#generate nnunet folder:

nnUnet_raw = Path.home() / 'nnUnet' / 'raw'
dataset_ID = 501
dataset_name = 'KidneyNCCT'

sources = {'NCCT': KiTS_dir / 'Paired' / 'NCCT',
           # 'CECTpaired': KiTS_dir / 'paired' / 'CECT',
           # 'CECTonly': KiTS_dir / 'CECT_only' / 'CECT',
           }

include_noised = True
Test_frac = 0.2 #for train test split
seed = 13 #initization - is that the word?
labels = {'background': 0, 'kidney': 1, 'tumor': 2, 'cyst': 3}


#functions for matching data:

def get_img_ID(filename):
    #handles noised versions so they match with their annotations
    match = re.search(r"\d{5}", filename)
    return match.group() if match else None

def find_cases():
    #pairs image and annotation
    cases = []
    for source_name, folder in sources.items(): #only one file being used currently, rest are hashed out but would loop through
        for img_path in sorted((folder / 'Images').glob('*.nii.gz')):
            annotation_path = folder / 'Annotations' / img_path.name #path to matching annotation
            if not annotation_path.exists():
                print(f'no annotation - {img_path.name}')
                continue
            is_noised = '_noised' in img_path.name
            if is_noised and not include_noised: continue

            patient = get_img_ID(img_path.name)
            cases.append({'case_name': f'{source_name}_{patient}' + ('_noised' if is_noised else ''),
                          'patient': patient,
                          'noised' : is_noised,
                          'image' : img_path.resolve(),
                          'label': annotation_path.resolve(),
            })
    
    return cases


#split complete patients (e.g. ones with both CECT and NCCT or noised and not) into same set
def split_patients(cases): 
    patients = sorted({case['patient'] for case in cases})
    random.Random(seed).shuffle(patients) # randomly smaple but keep entire patient sets together.
    #test split: (else part of train set)

    test_patients = set(patients[:max(1, round(len(patients) * Test_frac))]) 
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
    dataset_dir = nnUnet_raw/ f"Dataset{dataset_ID}_{dataset_name}"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    cases = split_patients(find_cases())
    cases = [c for c in cases if check_shape(c)]
    train_cases = [c for c in cases if c["split"] == "train"]

    write_JSON(dataset_dir, train_cases)
    write_split(dataset_dir, cases)
    print(f"{len(train_cases)} training scans, {len(cases) - len(train_cases)} test scans")
    print(f"Wrote {dataset_dir}")


if __name__ == "__main__":
    main()




