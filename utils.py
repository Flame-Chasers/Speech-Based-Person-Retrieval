"""Config loading and the on-disk layout of the pre-extracted ISA features.

``feature_dir`` (written by ``extract_features.py``)::

    feature_dir/
    ├── {train,test}_speech/   global.npy [N, 3584] float32 · tokens.npy [N, 32, 3584] float16 · pids.npy · ids.json
    ├── {train,test}_image/    global.npy [M, 3584] float32 · tokens.npy [M, 64, 3584] float16 · pids.npy · ids.json
    ├── {train,test}_top200.npy    ISA Top-200 gallery indices of every query, [N, 200]
    └── train_paired.npy           paired gallery index of every training query, [N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(description: str) -> tuple[dict[str, Any], argparse.Namespace]:
    """Parse ``--config`` (YAML) plus ``--opts key=value ...`` overrides (dotted keys)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/pro_spa.yaml")
    parser.add_argument("--opts", nargs="*", default=[], help="overrides, e.g. lssa.epochs=5 paths.output_dir=out")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for item in args.opts:
        key, value = item.split("=", 1)
        node = config
        *parents, leaf = key.split(".")
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = yaml.safe_load(value)
    return config, args


class FeatureSet:
    """Global embeddings, token states and identities of one split/modality."""

    def __init__(self, feature_dir: str | Path, split: str, modality: str, load_global: bool = True) -> None:
        root = Path(feature_dir) / f"{split}_{modality}"
        self.tokens = np.load(root / "tokens.npy", mmap_mode="r")
        self.pids = np.load(root / "pids.npy")
        self.ids = json.loads((root / "ids.json").read_text(encoding="utf-8"))
        self.embeddings = np.load(root / "global.npy") if load_global else None

    def __len__(self) -> int:
        return len(self.pids)
