import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="Run voxel masking analysis with the Transformer classifier.")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--leadfield_dir", type=str, required=True)
    parser.add_argument("--stc_dir", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--whole_segment_len", type=int, default=30000)
    parser.add_argument("--segment_size", type=int, default=10000)
    parser.add_argument("--step_size", type=int, default=5000)
    parser.add_argument("--num_samples", type=int, default=33)
    parser.add_argument("--batch_size", type=int, default=128)
    return parser.parse_args()


def main():
    args = parse_args()
    from source_analysis.voxel_masking import run_voxel_masking_analysis

    summary = run_voxel_masking_analysis(
        checkpoint_path=args.checkpoint_path,
        leadfield_dir=args.leadfield_dir,
        stc_dir=args.stc_dir,
        output_path=args.output_path,
        device=args.device,
        whole_segment_len=args.whole_segment_len,
        segment_size=args.segment_size,
        step_size=args.step_size,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
