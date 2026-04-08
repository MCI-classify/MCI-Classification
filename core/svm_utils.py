from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def extract_features(segment: np.ndarray) -> np.ndarray:
    mean = np.mean(segment, axis=1)
    std = np.std(segment, axis=1)
    rms = np.sqrt(np.mean(segment ** 2, axis=1))
    abs_mean = np.mean(np.abs(segment), axis=1)
    return np.concatenate([mean, std, rms, abs_mean], axis=0).astype(np.float32)


def build_train_feature_set(
    data_train: np.ndarray,
    label_train: np.ndarray,
    len_section: int,
    duration: int,
    sample_num_per_subject: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []
    max_start = duration - len_section

    for subject_data, subject_label in zip(data_train, label_train):
        for _ in range(sample_num_per_subject):
            start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
            segment = subject_data[:, start : start + len_section]
            features.append(extract_features(segment))
            labels.append(int(subject_label))

    return np.stack(features, axis=0), np.asarray(labels, dtype=np.int64)


def evaluate_subject_level(
    model,
    data_split: np.ndarray,
    label_split: np.ndarray,
    len_section: int,
    duration: int,
    sample_num: int,
    rng: np.random.Generator,
) -> Dict[str, object]:
    preds = []
    labels = []
    max_start = duration - len_section

    for subject_data, subject_label in zip(data_split, label_split):
        segment_preds = []
        for _ in range(sample_num):
            start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
            segment = subject_data[:, start : start + len_section]
            feat = extract_features(segment).reshape(1, -1)
            segment_preds.append(int(model.predict(feat)[0]))

        vote_count = np.bincount(np.asarray(segment_preds, dtype=np.int64), minlength=2)
        labels.append(int(subject_label))
        preds.append(int(np.argmax(vote_count)))

    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = np.asarray(preds, dtype=np.int64)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "y_true": y_true,
        "y_pred": y_pred,
    }
