import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch


def timestamped_run_name(prefix: str = "run") -> str:
    return datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S")


def parse_final_conv_length(value: str):
    value = value.strip().lower()
    if value == "auto":
        return "auto"
    return int(value)


def set_global_determinism(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def save_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)


def create_run_dirs(output_root: str, path_parts: Iterable[str], run_name: str, allow_overwrite: bool) -> Dict[str, Path]:
    run_root = Path(output_root).joinpath(*path_parts, run_name)
    if run_root.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Run folder '{run_root}' already exists. Use another --run_name or pass --allow_overwrite."
        )

    dirs = {
        "run_root": run_root,
        "checkpoints": run_root / "checkpoints",
        "records": run_root / "records",
        "plots": run_root / "plots",
        "roc": run_root / "roc",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs
