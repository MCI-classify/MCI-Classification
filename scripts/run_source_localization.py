import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="Run subject-level source localization and ROI distance analysis.")
    parser.add_argument("--subject_root", type=str, required=True)
    parser.add_argument("--subject", type=str, default="sample")
    parser.add_argument("--subjects_dir", type=str, default=None)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--show_plots", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    from source_analysis.subject_localization import run_subject_source_localization

    result = run_subject_source_localization(
        subject_root=args.subject_root,
        subject=args.subject,
        subjects_dir=args.subjects_dir,
        show_plots=args.show_plots,
    )
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
