#!/usr/bin/env python3
"""Convert local LeRobot v2.1 datasets to v3.0 format for current LeRobot."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any

import yaml


TARGETS = {
    "A": ("environments", "A"),
    "B": ("environments", "B"),
    "C": ("environments", "C"),
    "D": ("environments", "D"),
    "ABC": ("derived", "ABC"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=Path("configs/data_sources.yaml"), type=Path)
    parser.add_argument(
        "--target",
        action="append",
        choices=sorted(TARGETS),
        help="Dataset to convert. Repeat this flag; defaults to A and ABC.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print conversion commands without running them.")
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return cfg


def dataset_cfg(cfg: dict[str, Any], target: str) -> dict[str, Any]:
    section, key = TARGETS[target]
    return cfg[section][key]


def build_command(repo_id: str, root: str) -> list[str]:
    return [
        "python",
        "-m",
        "lerobot.scripts.convert_dataset_v21_to_v30",
        f"--repo-id={repo_id}",
        f"--root={root}",
        "--push-to-hub=false",
    ]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def patch_missing_stat_counts(root: str) -> None:
    """LeRobot v3 converter expects every per-episode feature stat to have count."""
    dataset_root = Path(root)
    episodes_path = dataset_root / "meta" / "episodes.jsonl"
    stats_path = dataset_root / "meta" / "episodes_stats.jsonl"
    if not episodes_path.exists() or not stats_path.exists():
        return

    episodes = read_jsonl(episodes_path)
    lengths = {
        int(row["episode_index"]): int(row.get("length", 1))
        for row in episodes
        if "episode_index" in row
    }
    stats_rows = read_jsonl(stats_path)
    changed = False

    for row in stats_rows:
        episode_index = int(row.get("episode_index", -1))
        count = [lengths.get(episode_index, 1)]
        for feature_stats in row.get("stats", {}).values():
            if isinstance(feature_stats, dict) and "count" not in feature_stats:
                feature_stats["count"] = count
                changed = True

    if changed:
        backup_path = stats_path.with_suffix(".jsonl.bak")
        if not backup_path.exists():
            backup_path.write_text(stats_path.read_text(encoding="utf-8"), encoding="utf-8")
        write_jsonl(stats_path, stats_rows)
        print(f"Patched missing stat counts in {stats_path}")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    targets = args.target or ["A", "ABC"]

    for target in targets:
        ds_cfg = dataset_cfg(cfg, target)
        patch_missing_stat_counts(ds_cfg["local_root"])
        command = build_command(repo_id=ds_cfg["repo_id"], root=ds_cfg["local_root"])
        print(shlex.join(command))
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
