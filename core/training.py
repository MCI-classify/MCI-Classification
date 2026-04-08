from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def _sample_crop_start(rng: np.random.Generator, duration: int, len_section: int) -> int:
    max_start = max(duration - len_section, 0)
    if max_start == 0:
        return 0
    return int(rng.integers(0, max_start + 1))


def train_one_epoch(model, dataloader, optimizer, criterion, device, rng, duration: int, len_section: int) -> Dict[str, float]:
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for features, labels in dataloader:
        features = features.float().to(device)
        labels = labels.long().to(device)

        if features.shape[-1] < len_section:
            raise ValueError(
                f"Training sample length {features.shape[-1]} is shorter than len_section={len_section}."
            )

        start = _sample_crop_start(rng, duration=duration, len_section=len_section)
        crop = features[:, :, start : start + len_section]

        optimizer.zero_grad()
        logits = model(crop)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        preds = torch.argmax(logits, dim=1)
        total_loss += loss.item()
        total_correct += torch.eq(preds, labels).sum().item()
        total_samples += labels.shape[0]

    return {
        "loss": total_loss / len(dataloader),
        "accuracy": total_correct / total_samples,
    }


def evaluate_with_random_crops(
    model,
    dataloader,
    criterion,
    device,
    rng,
    sample_num: int,
    duration: int,
    len_section: int,
) -> Dict[str, object]:
    model.eval()

    y_true_batches = []
    y_pred_batches = []
    y_prob_batches = []
    total_loss = 0.0

    with torch.no_grad():
        for features, labels in dataloader:
            features = features.float()
            labels = labels.long().to(device)

            if features.shape[-1] < len_section:
                raise ValueError(
                    f"Evaluation sample length {features.shape[-1]} is shorter than len_section={len_section}."
                )

            logits_sum = 0
            sample_loss_sum = 0.0

            for _ in range(sample_num):
                start = _sample_crop_start(rng, duration=duration, len_section=len_section)
                crop = features[:, :, start : start + len_section].to(device)
                logits = model(crop)
                logits_sum += logits
                if criterion is not None:
                    sample_loss_sum += criterion(logits, labels).item()

            logits_avg = logits_sum / sample_num
            probs = F.softmax(logits_avg, dim=1)[:, 1]
            preds = torch.argmax(logits_avg, dim=1)

            if criterion is not None:
                total_loss += sample_loss_sum / sample_num

            y_true_batches.append(labels.cpu().numpy())
            y_pred_batches.append(preds.cpu().numpy())
            y_prob_batches.append(probs.cpu().numpy())

    y_true = np.concatenate(y_true_batches)
    y_pred = np.concatenate(y_pred_batches)
    y_prob = np.concatenate(y_prob_batches)

    result = {
        "loss": total_loss / len(dataloader) if criterion is not None else None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }
    return result


def plot_learning_curves(
    history: Dict[str, list],
    title_prefix: str,
    output_path: Path,
    min_val_loss: Optional[float],
    max_val_accuracy: Optional[float],
    final_test_loss: Optional[float],
    final_test_accuracy: Optional[float],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    axes[0].set_title(
        f"{title_prefix} | Min Val Loss={min_val_loss:.3f} | Test Loss={final_test_loss:.3f}",
        fontsize=11,
    )
    axes[0].plot(history["epoch"], history["train_loss"], label="Train Loss")
    axes[0].plot(history["epoch"], history["val_loss"], label="Val Loss")
    axes[0].plot(history["epoch"], history["test_loss"], label="Test Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].set_title(
        f"{title_prefix} | Max Val Acc={max_val_accuracy:.3f} | Test Acc={final_test_accuracy:.3f}",
        fontsize=11,
    )
    axes[1].plot(history["epoch"], history["train_accuracy"], label="Train Accuracy")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="Val Accuracy")
    axes[1].plot(history["epoch"], history["test_accuracy"], label="Test Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
