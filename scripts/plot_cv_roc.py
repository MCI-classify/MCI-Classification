import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve


def parse_args():
    parser = argparse.ArgumentParser(description="Plot 5-fold ROC curves from saved label/probability arrays.")
    parser.add_argument("--roc_dir", type=str, required=True)
    parser.add_argument("--fold_num", type=int, default=5)
    parser.add_argument("--title", type=str, default="ROC Curve on Test Set")
    parser.add_argument("--output_path", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    roc_dir = Path(args.roc_dir)

    plt.figure(figsize=(6, 5))
    mean_fpr = np.linspace(0, 1, 100)
    tprs = []
    aucs = []

    for fold_index in range(args.fold_num):
        y_true = np.load(roc_dir / f"fold_{fold_index}_labels.npy")
        y_prob = np.load(roc_dir / f"fold_{fold_index}_probs.npy")

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0

        tprs.append(interp_tpr)
        aucs.append(roc_auc)
        plt.plot(fpr, tpr, lw=1, linestyle="--", label=f"Fold {fold_index + 1} (AUC = {roc_auc:.3f})")

    mean_tpr = np.mean(np.asarray(tprs), axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = auc(mean_fpr, mean_tpr)
    std_auc = np.std(aucs, ddof=1) if len(aucs) > 1 else 0.0

    plt.plot(mean_fpr, mean_tpr, color="red", lw=2, label=f"Mean ROC (AUC = {mean_auc:.3f} +- {std_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(args.title)
    plt.legend(loc="lower right")
    plt.tight_layout()

    if args.output_path is not None:
        output_path = Path(args.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300)

    plt.show()


if __name__ == "__main__":
    main()
