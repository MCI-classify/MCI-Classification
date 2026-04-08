import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.braindecode_models import build_braindecode_model
from core.neural_experiment import run_neural_cv_experiment
from core.utils import parse_final_conv_length


def parse_args():
    parser = argparse.ArgumentParser(description="Train Braindecode baselines for MCI classification.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="eegnetv4",
        choices=["deep4", "eegnetv1", "eegnetv4", "hybrid", "eegconformer"],
    )
    parser.add_argument("--data_path", type=str, default="data/signals.npy")
    parser.add_argument("--label_path", type=str, default="data/labels.npy")
    parser.add_argument("--output_root", type=str, default="outputs")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--allow_overwrite", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_channels", type=int, default=62)
    parser.add_argument("--duration", type=int, default=30000)
    parser.add_argument("--len_section", type=int, default=10000)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--fold_num", type=int, default=5)
    parser.add_argument("--sample_num", type=int, default=50)
    parser.add_argument("--print_loss_frequency", type=int, default=1)
    parser.add_argument("--checkpoint_interval", type=int, default=100)
    parser.add_argument("--final_conv_length", type=str, default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    final_conv_length = parse_final_conv_length(args.final_conv_length)

    def build_model():
        return build_braindecode_model(
            model_name=args.model_name,
            n_chans=args.num_channels,
            n_times=args.len_section,
            n_outputs=2,
            final_conv_length=final_conv_length,
        )

    run_neural_cv_experiment(
        args=args,
        build_model_fn=build_model,
        family_parts=["simple_models", args.model_name],
        summary_payload={"model_name": args.model_name},
        title_prefix=args.model_name,
    )


if __name__ == "__main__":
    main()
