import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from source_analysis.data_utils import inspect_source_inputs


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect source-analysis input arrays.")
    parser.add_argument("--signal_path", type=str, required=True)
    parser.add_argument("--moca_path", type=str, default=None)
    parser.add_argument("--embedding_path", type=str, default=None)
    parser.add_argument("--label_path", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    summary = inspect_source_inputs(
        signal_path=args.signal_path,
        moca_path=args.moca_path,
        embedding_path=args.embedding_path,
        label_path=args.label_path,
    )
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
