from pathlib import Path
from typing import Dict

import numpy as np
import torch

from core.transformer_model import TransformerModel


def _standard_prediction(logits: torch.Tensor) -> torch.Tensor:
    return 0.5 + logits[:, 1] / 2.0 - logits[:, 0] / 2.0


def _normalize_eeg(data: np.ndarray) -> np.ndarray:
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True)
    std[std < 1e-8] = 1.0
    return (data - mean) / std


def _build_masked_leadfield_batch(lead_field_matrix: np.ndarray, voxel_indices: np.ndarray) -> np.ndarray:
    batch = np.repeat(lead_field_matrix[np.newaxis, :, :], len(voxel_indices), axis=0)
    batch[np.arange(len(voxel_indices)), :, voxel_indices] = 0.0
    return batch


def run_voxel_masking_analysis(
    checkpoint_path: str,
    leadfield_dir: str,
    stc_dir: str,
    output_path: str,
    device: str = "cuda:0",
    whole_segment_len: int = 30000,
    segment_size: int = 10000,
    step_size: int = 5000,
    num_samples: int = 33,
    batch_size: int = 128,
) -> Dict[str, object]:
    leadfield_dir = Path(leadfield_dir)
    stc_dir = Path(stc_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch_device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    model = TransformerModel().to(torch_device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=torch_device))
    model.eval()

    num_segments = (whole_segment_len - segment_size) // step_size + 1
    source_analysis_matrix = []

    with torch.no_grad():
        for sample_index in range(num_samples):
            leadfield_matrix = np.load(leadfield_dir / f"leadfield_matrix_{sample_index}.npy")
            stc_matrix = np.load(stc_dir / f"stc_data_{sample_index}.npy")
            num_voxels = leadfield_matrix.shape[1]

            sample_delta_predictions = []
            for segment_index in range(num_segments):
                start = segment_index * step_size
                end = start + segment_size
                stc_segment = stc_matrix[:, start:end]

                baseline_eeg = _normalize_eeg(np.dot(leadfield_matrix, stc_segment)[np.newaxis, :, :]).astype(np.float32)
                baseline_tensor = torch.from_numpy(baseline_eeg).to(torch_device)
                baseline_prediction = _standard_prediction(model(baseline_tensor)).cpu().numpy()

                voxel_predictions = []
                for batch_start in range(0, num_voxels, batch_size):
                    voxel_indices = np.arange(batch_start, min(batch_start + batch_size, num_voxels))
                    masked_leadfields = _build_masked_leadfield_batch(leadfield_matrix, voxel_indices)
                    masked_eeg = _normalize_eeg(np.matmul(masked_leadfields, stc_segment)).astype(np.float32)
                    masked_tensor = torch.from_numpy(masked_eeg).to(torch_device)
                    voxel_predictions.extend(_standard_prediction(model(masked_tensor)).cpu().numpy())

                voxel_predictions = np.asarray(voxel_predictions, dtype=np.float32)
                sample_delta_predictions.append(voxel_predictions - baseline_prediction)

            source_analysis_matrix.append(np.asarray(sample_delta_predictions, dtype=np.float32))

    source_analysis_matrix = np.asarray(source_analysis_matrix, dtype=np.float32)
    np.save(output_path, source_analysis_matrix)

    return {
        "checkpoint_path": str(checkpoint_path),
        "leadfield_dir": str(leadfield_dir),
        "stc_dir": str(stc_dir),
        "output_path": str(output_path),
        "matrix_shape": list(source_analysis_matrix.shape),
    }
