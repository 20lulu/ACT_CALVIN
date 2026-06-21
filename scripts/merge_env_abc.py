#!/usr/bin/env python3
"""Merge local LeRobot Env A/B/C datasets into one joint training dataset."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=Path("configs/data_sources.yaml"), type=Path)
    parser.add_argument("--force", action="store_true", help="Replace an existing merged dataset.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned inputs and output only.")
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return cfg


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def episode_path(root: Path, info: dict[str, Any], episode_index: int) -> Path:
    pattern = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    chunks_size = int(info.get("chunks_size", 1000))
    episode_chunk = episode_index // chunks_size
    return root / pattern.format(episode_chunk=episode_chunk, episode_index=episode_index)


def collect_task_mapping(input_roots: list[Path]) -> tuple[list[dict[str, Any]], dict[tuple[int, int], int]]:
    task_to_new_index: dict[str, int] = {}
    old_to_new: dict[tuple[int, int], int] = {}
    tasks: list[dict[str, Any]] = []

    for dataset_idx, root in enumerate(input_roots):
        for row in read_jsonl(root / "meta" / "tasks.jsonl"):
            old_index = int(row.get("task_index", len(old_to_new)))
            task = str(row.get("task", ""))
            if task not in task_to_new_index:
                task_to_new_index[task] = len(task_to_new_index)
                tasks.append({"task_index": task_to_new_index[task], "task": task})
            old_to_new[(dataset_idx, old_index)] = task_to_new_index[task]

    return tasks, old_to_new


def remap_episode_tasks(row: dict[str, Any], dataset_idx: int, old_to_new: dict[tuple[int, int], int]) -> dict[str, Any]:
    remapped = dict(row)
    if "task_index" in remapped:
        remapped["task_index"] = old_to_new.get((dataset_idx, int(remapped["task_index"])), remapped["task_index"])
    if "task_indices" in remapped:
        remapped["task_indices"] = [
            old_to_new.get((dataset_idx, int(task_index)), task_index)
            for task_index in remapped["task_indices"]
        ]
    return remapped


def merge_stats(stats_payloads: list[dict[str, Any]], frame_counts: list[int]) -> dict[str, Any]:
    if not stats_payloads:
        return {}

    total = sum(frame_counts)
    if total <= 0:
        return stats_payloads[0]

    merged: dict[str, Any] = {}
    feature_names = set().union(*(payload.keys() for payload in stats_payloads))
    for feature in feature_names:
        feature_stats = [payload.get(feature, {}) for payload in stats_payloads]
        merged_feature: dict[str, Any] = {}
        first = next((item for item in feature_stats if item), {})

        for key in ("min", "max", "q01", "q99"):
            values = [item.get(key) for item in feature_stats if key in item]
            if not values:
                continue
            if key in ("min", "q01"):
                merged_feature[key] = pd.DataFrame(values).min(axis=0).tolist()
            else:
                merged_feature[key] = pd.DataFrame(values).max(axis=0).tolist()

        if all("mean" in item for item in feature_stats):
            means = pd.DataFrame([item["mean"] for item in feature_stats], dtype=float)
            weights = pd.Series(frame_counts, dtype=float)
            mean = means.mul(weights, axis=0).sum(axis=0) / total
            merged_feature["mean"] = mean.tolist()

            if all("std" in item for item in feature_stats):
                variances = pd.DataFrame([item["std"] for item in feature_stats], dtype=float) ** 2
                second_moment = (variances + means.pow(2)).mul(weights, axis=0).sum(axis=0) / total
                variance = (second_moment - mean.pow(2)).clip(lower=0)
                merged_feature["std"] = variance.pow(0.5).tolist()

        for key, value in first.items():
            merged_feature.setdefault(key, value)
        merged[feature] = merged_feature

    return merged


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    derived = cfg["derived"]["ABC"]
    input_roots = [Path(cfg["environments"][env]["local_root"]) for env in derived["members"]]
    output_root = Path(derived["local_root"])

    print("Inputs:")
    for root in input_roots:
        print(f"  - {root}")
    print(f"Output: {output_root}")
    if args.dry_run:
        return

    for root in input_roots:
        if not (root / "meta" / "info.json").exists():
            raise FileNotFoundError(f"Missing LeRobot dataset meta/info.json: {root}")

    if output_root.exists():
        if not args.force:
            raise FileExistsError(f"{output_root} already exists. Use --force to replace it.")
        shutil.rmtree(output_root)

    infos = [read_json(root / "meta" / "info.json") for root in input_roots]
    output_chunks_size = int(infos[0].get("chunks_size", 1000))
    tasks, old_to_new = collect_task_mapping(input_roots)
    episodes_out: list[dict[str, Any]] = []
    episodes_stats_out: list[dict[str, Any]] = []
    stats_payloads: list[dict[str, Any]] = []
    stats_frame_counts: list[int] = []

    new_episode_index = 0
    for dataset_idx, root in enumerate(input_roots):
        info = infos[dataset_idx]
        episodes = sorted(read_jsonl(root / "meta" / "episodes.jsonl"), key=lambda row: int(row["episode_index"]))
        stats_rows = {
            int(row["episode_index"]): row
            for row in read_jsonl(root / "meta" / "episodes_stats.jsonl")
            if "episode_index" in row
        }

        for episode in episodes:
            old_episode_index = int(episode["episode_index"])
            src_episode_path = episode_path(root, info, old_episode_index)
            output_chunk = new_episode_index // output_chunks_size
            dst_episode_path = (
                output_root
                / "data"
                / f"chunk-{output_chunk:03d}"
                / f"episode_{new_episode_index:06d}.parquet"
            )
            if not src_episode_path.exists():
                raise FileNotFoundError(f"Missing episode parquet: {src_episode_path}")

            dst_episode_path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.read_parquet(src_episode_path)
            if "episode_index" in df.columns:
                df["episode_index"] = new_episode_index
            df.to_parquet(dst_episode_path, index=False)

            remapped_episode = remap_episode_tasks(episode, dataset_idx, old_to_new)
            remapped_episode["episode_index"] = new_episode_index
            episodes_out.append(remapped_episode)

            if old_episode_index in stats_rows:
                stats_row = dict(stats_rows[old_episode_index])
                stats_row["episode_index"] = new_episode_index
                episodes_stats_out.append(stats_row)

            new_episode_index += 1

        stats_path = root / "meta" / "stats.json"
        if stats_path.exists():
            stats_payloads.append(read_json(stats_path))
            stats_frame_counts.append(int(info.get("total_frames", 0)))

    first_info = dict(infos[0])
    total_episodes = len(episodes_out)
    total_frames = sum(int(row.get("length", 0)) for row in episodes_out)
    first_info.update(
        {
            "repo_id": derived.get("repo_id", "local/calvin_env_abc"),
            "total_episodes": total_episodes,
            "total_frames": total_frames,
            "total_tasks": len(tasks),
            "total_chunks": max(1, math.ceil(total_episodes / output_chunks_size)),
            "chunks_size": output_chunks_size,
            "splits": {"train": f"0:{total_episodes}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "source_environments": list(derived["members"]),
        }
    )

    write_json(output_root / "meta" / "info.json", first_info)
    write_jsonl(output_root / "meta" / "episodes.jsonl", episodes_out)
    write_jsonl(output_root / "meta" / "tasks.jsonl", tasks)
    if episodes_stats_out:
        write_jsonl(output_root / "meta" / "episodes_stats.jsonl", episodes_stats_out)
    if stats_payloads:
        write_json(output_root / "meta" / "stats.json", merge_stats(stats_payloads, stats_frame_counts))

    print(f"Merged {total_episodes} episodes and {total_frames} frames into {output_root}")


if __name__ == "__main__":
    main()
