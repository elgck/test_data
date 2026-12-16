"""Label numbers used across the repo."""

# KiTS annotations, and what the fine-tuned model is trained to output
KITS_LABELS = {'background': 0, 'kidney': 1, 'tumor': 2, 'cyst': 3}

# TotalSegmentator 'total' task: the classes this project cares about
TOTALSEG_KIDNEY_CLASSES = ['kidney_right', 'kidney_left', 'kidney_cyst_left', 'kidney_cyst_right']
TOTALSEG_LABELS = {'kidney_right': 2, 'kidney_left': 3, 'kidney_cyst_left': 23, 'kidney_cyst_right': 24}
