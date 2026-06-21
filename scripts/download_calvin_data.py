#!/usr/bin/env python3
"""Download CALVIN LeRobot subdirectories from the challenge Hugging Face repo.

This script intentionally does not run training. It prepares local directories
that can be passed to LeRobot through dataset.root.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=Path("configs/data_sources.yaml"), type=Path)
    parser.add_argument(
        "--env",
        action="append",
        choices=["A", "B", "C", "D"],
        help="Environment to download. Repeat the flag; defaults to all four.",
    )
    parser.add_argument("--force", action="store_true", help="Replace existing local directories or symlinks.")
    parser.add_argument(
        "--link-mode",
        choices=["symlink", "copy"],
        default="symlink",
        help="Use symlinks by default to avoid duplicating the large dataset.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return cfg


def remove_existing(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def prepare_subdir(snapshot_root: Path, subdir: str, local_root: Path, force: bool, link_mode: str) -> None:
    src = snapshot_root / subdir
    if not src.exists():
        raise FileNotFoundError(f"Downloaded snapshot does not contain {subdir}")
    if local_root.exists() or local_root.is_symlink():
        if not force:
            print(f"Skip existing directory: {local_root}")
            return
        remove_existing(local_root)
    local_root.parent.mkdir(parents=True, exist_ok=True)
    if link_mode == "symlink":
        local_root.symlink_to(src.resolve(), target_is_directory=True)
        print(f"Linked {local_root} -> {src}")
    else:
        shutil.copytree(src, local_root)
        print(f"Copied {local_root}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    source = cfg["source"]
    envs = args.env or ["A", "B", "C", "D"]

    allow_patterns = [
        f"{cfg['environments'][env]['hf_subdir']}/**"
        for env in envs
    ]
    snapshot_path = snapshot_download(
        repo_id=source["hf_repo_id"],
        repo_type="dataset",
        revision=source.get("revision", "main"),
        allow_patterns=allow_patterns,
    )
    snapshot_root = Path(snapshot_path)

    for env in envs:
        env_cfg = cfg["environments"][env]
        prepare_subdir(
            snapshot_root=snapshot_root,
            subdir=env_cfg["hf_subdir"],
            local_root=Path(env_cfg["local_root"]),
            force=args.force,
            link_mode=args.link_mode,
        )


if __name__ == "__main__":
    main()
