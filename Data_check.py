"script to check CT images in test data"
import nibabel as nib

from pathlib import Path

script_dir = Path(__file__).resolve().parent
test_data_dir = Path.home() / "data" / "Test-Data"
data_folders = ["cancerverse", "KiTS", "TCGA_all_masked"]


def unpack_data(file_path):
    img_CT = nib.load(file_path)
    shape = img_CT.shape
    spacing = img_CT.header.get_zooms()[:3]

    return shape, spacing

def find_annotation(img_path):
    if img_path.parent.name != "Images": #based on the current file structure - only the KiTS data is in folder called images, the rest dont have images seperate from annotation as there is no annnotation
        return None
    annotation_path = img_path.parent.parent / "Annotations" / img_path.name
    return annotation_path if annotation_path.exists() else None

paired = []
used_annotations = set()


for folder in data_folders:
    dataset_dir = test_data_dir / folder
    found_files = sorted(dataset_dir.rglob("*.nii.gz"))
    #no. of found files:
    print(f" {folder} dataset has {len(found_files)} files")

    for found_file_path in found_files:
        if folder == "KiTS" and "Masked" in found_file_path.parts:
            continue # if the file is form KiTS folder and is a Masked scan, it will be skipped.
        if "Annotations" in found_file_path.parts:
            continue # if annotations picked up, we want to combine them with their images not treat them on their own

        annotation = find_annotation(found_file_path)
        if annotation:
            used_annotations.add(annotation)
        paired.append((folder, found_file_path, annotation))



# check image has annotations

for folder, found_file_path, annotation in paired:
    rel_path = found_file_path.relative_to(test_data_dir)

    try:
        img_shape, img_spacing = unpack_data(found_file_path)
        update = f"{rel_path} shape={img_shape} spacing={img_spacing}"

        if annotation:
            annotation_shape, annotation_spacing = unpack_data(annotation)
            match_img = (annotation_shape == img_shape)

            mismatch_info = f"mismatch {annotation_shape}"


            update += f"annotation {'ok' if match_img else mismatch_info}"

        else:
            update += "no annotation"


    except Exception as e:
        print(f"failed{rel_path}: {e}")

                






