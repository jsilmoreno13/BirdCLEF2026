# This file converts species/class labels into numeric target vectors that the CNN can learn from.

import numpy as np
import pandas as pd

from src.config import SAMPLE_SUBMISSION_CSV, NUM_CLASSES


def load_class_names(sample_submission_path=SAMPLE_SUBMISSION_CSV):
    # Load class names in the exact order required for Kaggle submission.

    sample_submission = pd.read_csv(sample_submission_path)

    class_names = list(sample_submission.columns)

    if "row_id" in class_names:
        class_names.remove("row_id")

    return class_names


def create_label_maps(class_names):
    # Create mappings between class labels and numeric indexes.

    label_to_idx = {}
    idx_to_label = {}

    for idx, label in enumerate(class_names):
        label_to_idx[label] = idx
        idx_to_label[idx] = label

    return label_to_idx, idx_to_label


def make_target_vector(labels, label_to_idx, num_classes=NUM_CLASSES):
    target = np.zeros(num_classes, dtype=np.float32)

    for label in labels:
        if label in label_to_idx:
            class_index = label_to_idx[label]
            target[class_index] = 1.0

    return target
