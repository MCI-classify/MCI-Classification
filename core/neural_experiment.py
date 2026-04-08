import copy
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .data import build_dataloader, build_fold_splits, get_fold_split, load_subject_level_data
from .training import evaluate_with_random_crops, plot_learning_curves, train_one_epoch
from .utils import create_run_dirs, save_json, set_global_determinism, timestamped_run_name


@torch.no_grad()
def _load_best_model(build_model_fn: Callable[[], torch.nn.Module], checkpoint_path: Path, device: torch.device):
    model = build_model_fn().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    return model


def run_neural_cv_experiment(
    args,
    build_model_fn: Callable[[], torch.nn.Module],
    family_parts: List[str],
    summary_payload: Dict[str, object],
    title_prefix: str,
) -> None:
    set_global_determinism(args.seed)
    device = torch.device(args.device)

    data, labels = load_subject_level_data(
        data_path=args.data_path,
        label_path=args.label_path,
        num_channels=args.num_channels,
        duration=args.duration,
        normalize=True,
    )
    data_splits, label_splits = build_fold_splits(data, labels, args.fold_num)

    run_name = args.run_name or timestamped_run_name()
    dirs = create_run_dirs(args.output_root, family_parts, run_name, args.allow_overwrite)

    config_payload = dict(vars(args))
    config_payload.update(
        {
            "device": str(device),
            "run_name": run_name,
            "family_parts": family_parts,
        }
    )
    save_json(dirs["run_root"] / "config.json", config_payload)

    all_fold_results = []

    print("run_root:", dirs["run_root"])
    print("device:", device)
    print("data shape:", data.shape)

    for fold_index in range(args.fold_num):
        split = get_fold_split(data_splits, label_splits, fold_index)
        fold_seed = args.seed + fold_index * 1000
        rng_train = np.random.default_rng(fold_seed)
        rng_val = np.random.default_rng(fold_seed + 1)
        rng_test = np.random.default_rng(fold_seed + 2)
        rng_final_test = np.random.default_rng(fold_seed + 3)

        train_gen = torch.Generator()
        train_gen.manual_seed(fold_seed)

        train_loader = build_dataloader(
            split["train_data"],
            split["train_labels"],
            batch_size=args.batch_size,
            shuffle=True,
            generator=train_gen,
        )
        val_loader = build_dataloader(
            split["val_data"],
            split["val_labels"],
            batch_size=args.batch_size,
            shuffle=False,
        )
        test_loader = build_dataloader(
            split["test_data"],
            split["test_labels"],
            batch_size=args.batch_size,
            shuffle=False,
        )

        model = build_model_fn().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

        best_val_accuracy = float("-inf")
        best_val_loss = float("inf")
        best_state_dict = copy.deepcopy(model.state_dict())
        best_checkpoint_path = dirs["checkpoints"] / f"fold_{fold_index}_best.pt"

        history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "test_loss": [],
            "train_accuracy": [],
            "val_accuracy": [],
            "test_accuracy": [],
        }

        print(f"\n===== Fold {fold_index} =====")
        print("train:", split["train_data"].shape, split["train_labels"].shape)
        print("val:", split["val_data"].shape, split["val_labels"].shape)
        print("test:", split["test_data"].shape, split["test_labels"].shape)

        for epoch in range(args.epochs):
            train_metrics = train_one_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                rng=rng_train,
                duration=args.duration,
                len_section=args.len_section,
            )
            val_metrics = evaluate_with_random_crops(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                device=device,
                rng=rng_val,
                sample_num=args.sample_num,
                duration=args.duration,
                len_section=args.len_section,
            )
            test_metrics = evaluate_with_random_crops(
                model=model,
                dataloader=test_loader,
                criterion=criterion,
                device=device,
                rng=rng_test,
                sample_num=args.sample_num,
                duration=args.duration,
                len_section=args.len_section,
            )

            history["epoch"].append(epoch)
            history["train_loss"].append(train_metrics["loss"])
            history["val_loss"].append(val_metrics["loss"])
            history["test_loss"].append(test_metrics["loss"])
            history["train_accuracy"].append(train_metrics["accuracy"])
            history["val_accuracy"].append(val_metrics["accuracy"])
            history["test_accuracy"].append(test_metrics["accuracy"])

            val_is_better = (
                val_metrics["accuracy"] > best_val_accuracy
                or (
                    np.isclose(val_metrics["accuracy"], best_val_accuracy)
                    and val_metrics["loss"] < best_val_loss
                )
            )
            if val_is_better:
                best_val_accuracy = val_metrics["accuracy"]
                best_val_loss = val_metrics["loss"]
                best_state_dict = copy.deepcopy(model.state_dict())
                torch.save(best_state_dict, best_checkpoint_path)

            if args.checkpoint_interval > 0 and (epoch + 1) % args.checkpoint_interval == 0:
                snapshot_path = dirs["checkpoints"] / f"fold_{fold_index}_epoch_{epoch + 1}.pt"
                torch.save(best_state_dict, snapshot_path)

            if epoch % args.print_loss_frequency == 0:
                print(
                    f"epoch={epoch} train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
                    f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
                    f"test_loss={test_metrics['loss']:.4f} test_acc={test_metrics['accuracy']:.4f}"
                )

        np.save(dirs["records"] / f"train_loss_fold_{fold_index}.npy", np.asarray(history["train_loss"], dtype=np.float32))
        np.save(dirs["records"] / f"val_loss_fold_{fold_index}.npy", np.asarray(history["val_loss"], dtype=np.float32))
        np.save(dirs["records"] / f"test_loss_fold_{fold_index}.npy", np.asarray(history["test_loss"], dtype=np.float32))
        np.save(dirs["records"] / f"train_acc_fold_{fold_index}.npy", np.asarray(history["train_accuracy"], dtype=np.float32))
        np.save(dirs["records"] / f"val_acc_fold_{fold_index}.npy", np.asarray(history["val_accuracy"], dtype=np.float32))
        np.save(dirs["records"] / f"test_acc_fold_{fold_index}.npy", np.asarray(history["test_accuracy"], dtype=np.float32))

        best_model = _load_best_model(build_model_fn, best_checkpoint_path, device)
        final_test_metrics = evaluate_with_random_crops(
            model=best_model,
            dataloader=test_loader,
            criterion=criterion,
            device=device,
            rng=rng_final_test,
            sample_num=args.sample_num,
            duration=args.duration,
            len_section=args.len_section,
        )

        np.save(dirs["roc"] / f"fold_{fold_index}_labels.npy", final_test_metrics["y_true"])
        np.save(dirs["roc"] / f"fold_{fold_index}_preds.npy", final_test_metrics["y_pred"])
        np.save(dirs["roc"] / f"fold_{fold_index}_probs.npy", final_test_metrics["y_prob"])

        fold_payload = {
            "fold_index": fold_index,
            "best_checkpoint": str(best_checkpoint_path),
            "best_val_accuracy": float(best_val_accuracy),
            "best_val_loss": float(best_val_loss),
            "test_loss": float(final_test_metrics["loss"]),
            "test_accuracy": float(final_test_metrics["accuracy"]),
            "test_precision": float(final_test_metrics["precision"]),
            "test_recall": float(final_test_metrics["recall"]),
            "test_f1": float(final_test_metrics["f1"]),
        }
        all_fold_results.append(fold_payload)
        save_json(dirs["records"] / f"fold_{fold_index}_result.json", fold_payload)

        plot_learning_curves(
            history=history,
            title_prefix=f"{title_prefix} | fold {fold_index}",
            output_path=dirs["plots"] / f"fold_{fold_index}.png",
            min_val_loss=best_val_loss,
            max_val_accuracy=best_val_accuracy,
            final_test_loss=final_test_metrics["loss"],
            final_test_accuracy=final_test_metrics["accuracy"],
        )

    summary = dict(summary_payload)
    summary.update(
        {
            "run_name": run_name,
            "device": str(device),
            "fold_num": args.fold_num,
            "len_section": args.len_section,
            "duration": args.duration,
            "sample_num": args.sample_num,
            "fold_results": all_fold_results,
        }
    )
    save_json(dirs["records"] / "summary.json", summary)
