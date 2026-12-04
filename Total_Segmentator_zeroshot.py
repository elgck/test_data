import nibabel as nib
import numpy as np
from pathlib import Path
from totalsegmentator.python_api import totalsegmentator



script_dir = Path(__file__).resolve().parent
test_data_dir = Path.home() / "data" / "Test-Data"

# testing the zeroshot inference with KiTS NCCT - accurate for a real opportunistic screening scenario 

KiTS_dir = test_data_dir / 'KiTS' / 'Paired' / 'NCCT'
img_dir = KiTS_dir / 'Images'
annotation_dir = KiTS_dir / 'Annotations'

KIDNEY_RIGHT = 2
KIDNEY_LEFT = 3


#Dice function metric - count where overlap is (for the annotations)

def dice_score(prediction, g_truth):
    """Dice overlap between two binary masks (1 = perfect, 0 = no overlap)."""
    prediction = prediction.astype(bool)
    g_truth = g_truth.astype(bool)          # "=" not "-"
    denom = prediction.sum() + g_truth.sum()
    if denom == 0:
        return 1.0
    return 2 * (prediction & g_truth).sum() / denom


def segment_kidneys(img_path): 
    img = nib.load(str(img_path))
    segment = totalsegmentator(img, task = 'total', roi_subset = ['kidney_right', 'kidney_left'],quiet = True )
    segment_data = np.asarray(segment.dataobj)
    return (segment_data == KIDNEY_RIGHT) | (segment_data == KIDNEY_LEFT)

def evaluate_case(img_path):
    predicted_kidney = segment_kidneys(img_path)

    annotation_path = annotation_dir / img_path.name
    if not annotation_path.exists():
        print(f'{img_path.name} no annotation detected')
        return

    annotation_data = np.asarray(nib.load(annotation_path).dataobj)
    if annotation_data.shape != predicted_kidney.shape:
        print(f'{img_path.name} shape mismatch')
        return
 
    g_truth_parenchyma = annotation_data == 1 # kidney tissue only (healthy)
    g_truth_whole_organ = annotation_data > 0 # kidney tissue, + possible tumour + cyst


    dice_parenchyma = dice_score(predicted_kidney, g_truth_parenchyma)
    dice_whole = dice_score(predicted_kidney, g_truth_whole_organ)

    print(f"{img_path.name}  Dice(parenchyma): {dice_parenchyma:.4f}  Dice(whole organ): {dice_whole:.4f}")
    


def main():
    for img_path in sorted(img_dir.glob("*.nii.gz")):
        if "noised" in img_path.name:
            continue  # skip noised versions for now - just testing the pipeline
        try:
            evaluate_case(img_path)
        except Exception as e:
            print(f"FAILED {img_path.name}: {e}")


if __name__ == "__main__":
    main()




