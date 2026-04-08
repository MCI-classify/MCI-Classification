from typing import Dict, Tuple

import numpy as np
import torch
import torch.utils.data as Data


def standardize_signal_shape(data: np.ndarray, num_channels: int) -> np.ndarray:
    data = np.asarray(data)

    if data.ndim == 4 and data.shape[1] == 1:
        data = data[:, 0, :, :]
    elif data.ndim != 3:
        raise ValueError(f"Unsupported data shape {data.shape}. Expected (N, C, T) or (N, 1, C, T).")

    if data.shape[1] != num_channels and data.shape[2] == num_channels:
        data = np.transpose(data, (0, 2, 1))

    if data.shape[1] != num_channels:
        raise ValueError(f"Channel mismatch: got shape {data.shape}, expected channel dimension {num_channels}.")

    return data


def load_subject_level_data(
    data_path: str,
    label_path: str,
    num_channels: int = 62,
    duration: int = 30000,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(data_path)
    labels = np.load(label_path)

    if data.shape[0] != labels.shape[0]:
        raise ValueError(f"Sample count mismatch: data has {data.shape[0]}, labels have {labels.shape[0]}.")

    data = standardize_signal_shape(data, num_channels=num_channels)

    if data.shape[-1] != duration:
        raise ValueError(f"Time length mismatch: data has {data.shape[-1]}, but duration={duration}.")

    data = data.astype(np.float32)
    labels = labels.astype(np.int64)

    if normalize:
        flat = data.reshape(data.shape[0], -1)
        mean = np.mean(flat, axis=1, keepdims=True)
        std = np.std(flat, axis=1, keepdims=True)
        std[std < 1e-8] = 1.0
        flat = (flat - mean) / std
        data = flat.reshape(data.shape).astype(np.float32)

    return data, labels


def build_fold_splits(data: np.ndarray, labels: np.ndarray, fold_num: int):
    return np.array_split(data, fold_num, axis=0), np.array_split(labels, fold_num, axis=0)


def get_fold_split(data_splits, label_splits, fold_index: int) -> Dict[str, np.ndarray]:
    data_train = np.concatenate(data_splits[:fold_index] + data_splits[fold_index + 1 :], axis=0)
    label_train = np.concatenate(label_splits[:fold_index] + label_splits[fold_index + 1 :], axis=0)

    data_val_test = data_splits[fold_index]
    label_val_test = label_splits[fold_index]
    half = data_val_test.shape[0] // 2

    data_val = data_val_test[:half]
    label_val = label_val_test[:half]
    data_test = data_val_test[half:]
    label_test = label_val_test[half:]

    return {
        "train_data": data_train,
        "train_labels": label_train,
        "val_data": data_val,
        "val_labels": label_val,
        "test_data": data_test,
        "test_labels": label_test,
    }


def build_dataloader(
    data: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    generator: torch.Generator = None,
) -> Data.DataLoader:
    dataset = Data.TensorDataset(torch.from_numpy(data), torch.from_numpy(labels))
    return Data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )
