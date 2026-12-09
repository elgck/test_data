import json
from pathlib import Path

# Folder holding TotalSegmentator's plans.json (check the name with `ls` in step 3a)
totalseg_model_dir = (Path.home() / '.totalsegmentator' / 'nnunet' / 'results'
                      / 'Dataset291_TotalSegmentator_part1_organs_1559subj'
                      / 'nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres')

our_dataset = 'Dataset501_KidneyNCCT'
new_plans_name = 'nnUNetPlans_TotalSeg'
preprocessed_dir = Path.home() / 'nnUnet' / 'preprocessed' / our_dataset


def main():
    # json.load reads a JSON file into a Python dict
    with open(totalseg_model_dir / 'plans.json') as f:
        plans = json.load(f)

    # Keep TotalSegmentator's network design, but label it as ours
    plans['dataset_name'] = our_dataset
    plans['plans_name'] = new_plans_name

    out_path = preprocessed_dir / f'{new_plans_name}.json'
    with open(out_path, 'w') as f:
        json.dump(plans, f, indent=2)
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()