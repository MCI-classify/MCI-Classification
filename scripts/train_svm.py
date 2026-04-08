import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.data import build_fold_splits, get_fold_split, load_subject_level_data
from core.svm_utils import build_train_feature_set, evaluate_subject_level
from core.utils import create_run_dirs, save_json, set_global_determinism, timestamped_run_name


def parse_args():
    parser = argparse.ArgumentParser(description="Train the SVM baseline for MCI classification.")
    parser.add_argument("--data_path", type=str, default="data/signals.npy")
    parser.add_argument("--label_path", type=str, default="data/labels.npy")
    parser.add_argument("--output_root", type=str, default="outputs")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--allow_overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_channels", type=int, default=62)
    parser.add_argument("--duration", type=int, default=30000)
    parser.add_argument("--len_section", type=int, default=10000)
    parser.add_argument("--fold_num", type=int, default=5)
    parser.add_argument("--train_sample_num", type=int, default=20)
    parser.add_argument("--eval_sample_num", type=int, default=50)
    parser.add_argument("--kernel", type=str, default="rbf", choices=["linear", "rbf", "poly", "sigmoid"])
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--gamma", type=str, default="scale")
    parser.add_argument("--class_weight_balanced", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_global_determinism(args.seed)

    data, labels = load_subject_level_data(
        data_path=args.data_path,
        label_path=args.label_path,
        num_channels=args.num_channels,
        duration=args.duration,
        normalize=True,
    )
    data_splits, label_splits = build_fold_splits(data, labels, args.fold_num)

    run_name = args.run_name or timestamped_run_name(prefix="svm")
    dirs = create_run_dirs(args.output_root, ["svm"], run_name, args.allow_overwrite)
    save_json(dirs["run_root"] / "config.json", dict(vars(args), run_name=run_name))

    print("run_root:", dirs["run_root"])
    print("data shape:", data.shape)

    all_fold_results = []

    for fold_index in range(args.fold_num):
        split = get_fold_split(data_splits, label_splits, fold_index)
        rng = np.random.default_rng(args.seed + fold_index)

        x_train, y_train = build_train_feature_set(
            data_train=split["train_data"],
            label_train=split["train_labels"],
            len_section=args.len_section,
            duration=args.duration,
            sample_num_per_subject=args.train_sample_num,
            rng=rng,
        )

        class_weight = "balanced" if args.class_weight_balanced else None
        model = make_pipeline(
            StandardScaler(),
            SVC(
                kernel=args.kernel,
                C=args.C,
                gamma=args.gamma,
                probability=False,
                class_weight=class_weight,
                random_state=args.seed + fold_index,
            ),
        )
        model.fit(x_train, y_train)

        val_metrics = evaluate_subject_level(
            model=model,
            data_split=split["val_data"],
            label_split=split["val_labels"],
            len_section=args.len_section,
            duration=args.duration,
            sample_num=args.eval_sample_num,
            rng=rng,
        )
        test_metrics = evaluate_subject_level(
            model=model,
            data_split=split["test_data"],
            label_split=split["test_labels"],
            len_section=args.len_section,
            duration=args.duration,
            sample_num=args.eval_sample_num,
            rng=rng,
        )

        fold_payload = {
            "fold_index": fold_index,
            "train_subject_num": int(split["train_data"].shape[0]),
            "train_feature_num": int(x_train.shape[0]),
            "val_subject_num": int(split["val_data"].shape[0]),
            "test_subject_num": int(split["test_data"].shape[0]),
            "val": {
                "accuracy": val_metrics["accuracy"],
                "precision": val_metrics["precision"],
                "recall": val_metrics["recall"],
                "f1": val_metrics["f1"],
            },
            "test": {
                "accuracy": test_metrics["accuracy"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
            },
        }
        all_fold_results.append(fold_payload)
        save_json(dirs["records"] / f"fold_{fold_index}_result.json", fold_payload)

    summary = {
        "model_name": "svm",
        "run_name": run_name,
        "fold_num": args.fold_num,
        "len_section": args.len_section,
        "duration": args.duration,
        "train_sample_num": args.train_sample_num,
        "eval_sample_num": args.eval_sample_num,
        "kernel": args.kernel,
        "C": args.C,
        "gamma": args.gamma,
        "class_weight_balanced": args.class_weight_balanced,
        "fold_results": all_fold_results,
    }
    save_json(dirs["records"] / "summary.json", summary)


if __name__ == "__main__":
    main()
