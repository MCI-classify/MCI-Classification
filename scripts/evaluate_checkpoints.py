import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.braindecode_models import build_braindecode_model
from core.data import build_dataloader, build_fold_splits, get_fold_split, load_subject_level_data
from core.training import evaluate_with_random_crops
from core.transformer_model import TransformerModel
from core.utils import parse_final_conv_length, save_json, set_global_determinism


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate saved checkpoints and export metrics plus ROC arrays.")
    parser.add_argument("--family", type=str, default="transformer", choices=["transformer", "simple"])
    parser.add_argument("--model_name", type=str, default="eegnetv4")
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--checkpoint_pattern", type=str, default="fold_{fold}_best.pt")
    parser.add_argument("--data_path", type=str, default="data/signals.npy")
    parser.add_argument("--label_path", type=str, default="data/labels.npy")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_channels", type=int, default=62)
    parser.add_argument("--duration", type=int, default=30000)
    parser.add_argument("--len_section", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--fold_num", type=int, default=5)
    parser.add_argument("--sample_num", type=int, default=50)
    parser.add_argument("--final_conv_length", type=str, default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    set_global_determinism(args.seed)
    device = torch.device(args.device)
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data, labels = load_subject_level_data(
        data_path=args.data_path,
        label_path=args.label_path,
        num_channels=args.num_channels,
        duration=args.duration,
        normalize=True,
    )
    data_splits, label_splits = build_fold_splits(data, labels, args.fold_num)
    criterion = nn.CrossEntropyLoss()
    final_conv_length = parse_final_conv_length(args.final_conv_length)

    if args.family == "transformer":
        def build_model():
            return TransformerModel()
    else:
        def build_model():
            return build_braindecode_model(
                model_name=args.model_name,
                n_chans=args.num_channels,
                n_times=args.len_section,
                n_outputs=2,
                final_conv_length=final_conv_length,
            )

    all_fold_results = []

    for fold_index in range(args.fold_num):
        split = get_fold_split(data_splits, label_splits, fold_index)
        test_loader = build_dataloader(
            split["test_data"],
            split["test_labels"],
            batch_size=args.batch_size,
            shuffle=False,
        )
        rng = np.random.default_rng(args.seed + fold_index * 1000 + 3)

        checkpoint_path = checkpoint_dir / args.checkpoint_pattern.format(fold=fold_index)
        model = build_model().to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

        metrics = evaluate_with_random_crops(
            model=model,
            dataloader=test_loader,
            criterion=criterion,
            device=device,
            rng=rng,
            sample_num=args.sample_num,
            duration=args.duration,
            len_section=args.len_section,
        )

        np.save(output_dir / f"fold_{fold_index}_labels.npy", metrics["y_true"])
        np.save(output_dir / f"fold_{fold_index}_preds.npy", metrics["y_pred"])
        np.save(output_dir / f"fold_{fold_index}_probs.npy", metrics["y_prob"])

        fold_payload = {
            "fold_index": fold_index,
            "checkpoint": str(checkpoint_path),
            "test_loss": float(metrics["loss"]),
            "test_accuracy": float(metrics["accuracy"]),
            "test_precision": float(metrics["precision"]),
            "test_recall": float(metrics["recall"]),
            "test_f1": float(metrics["f1"]),
        }
        all_fold_results.append(fold_payload)

    save_json(
        output_dir / "summary.json",
        {
            "family": args.family,
            "model_name": "transformer" if args.family == "transformer" else args.model_name,
            "checkpoint_dir": str(checkpoint_dir),
            "fold_results": all_fold_results,
        },
    )


if __name__ == "__main__":
    main()
