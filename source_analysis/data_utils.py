from pathlib import Path
from typing import Dict, Optional

import numpy as np


def _summarize_array(path: Path) -> Dict[str, object]:
    array = np.load(path, mmap_mode="r")
    return {
        "path": str(path),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
    }


def inspect_source_inputs(
    signal_path: str,
    moca_path: Optional[str] = None,
    embedding_path: Optional[str] = None,
    label_path: Optional[str] = None,
) -> Dict[str, Dict[str, object]]:
    summary = {"signals": _summarize_array(Path(signal_path))}

    if moca_path is not None:
        summary["moca"] = _summarize_array(Path(moca_path))
    if embedding_path is not None:
        summary["embedding"] = _summarize_array(Path(embedding_path))
    if label_path is not None:
        summary["labels"] = _summarize_array(Path(label_path))

    return summary
