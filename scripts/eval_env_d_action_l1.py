#!/usr/bin/env python3
"""Evaluate zero-shot action error on Env D dataset.

This is an offline zero-shot metric: the policy only sees observations from Env D
and is compared against expert actions stored in the held-out Env D dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-d-root", default="data/processed/calvin_env_d_lerobot", type=Path)
    parser.add_argument("--repo-id", default="local/calvin_env_d")
    parser.add_argument("--model", action="append", required=True, help="NAME=CHECKPOINT_PATH")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-frames", type=int, default=20000)
    parser.add_argument(
        "--dims",
        type=int,
        nargs="+",
        default=None,
        help="Action dimensions to evaluate. Example: --dims 0 1 2 3 4 5 excludes gripper.",
    )
    parser.add_argument(
        "--dim-names",
        nargs="+",
        default=["x", "y", "z", "rx", "ry", "rz", "gripper"],
        help="Names for action dimensions.",
    )
    parser.add_argument("--l1-only", action="store_true", help="Only write/print Action L1 metrics.")
    parser.add_argument("--out", default=Path("outputs/results/env_d/action_l1_summary.csv"), type=Path)
    parser.add_argument("--json-out", default=Path("outputs/results/env_d/action_error_summary.json"), type=Path)
    return parser.parse_args()


def parse_model(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError("--model must use NAME=CHECKPOINT_PATH format")
    name, path = value.split("=", 1)
    return name, Path(path)


def resolve_policy_dir(path: Path) -> Path:
    candidates = [
        path,
        path / "pretrained_model",
        path / "checkpoints" / "020000" / "pretrained_model",
        path / "checkpoints" / "020000",
        path / "checkpoints" / "last" / "pretrained_model",
        path / "checkpoints" / "last",
    ]
    for candidate in candidates:
        if (candidate / "model.safetensors").exists() or (candidate / "config.json").exists():
            return candidate
    raise FileNotFoundError(f"Could not find a LeRobot policy checkpoint under {path}")


def to_device_batch(item: dict, device: str) -> dict:
    batch = {}
    for key, value in item.items():
        if torch.is_tensor(value):
            batch[key] = value.unsqueeze(0).to(device, non_blocking=True)
    return batch


def item_episode_index(item: dict) -> int | None:
    value = item.get("episode_index")
    if value is None:
        return None
    if torch.is_tensor(value):
        return int(value.item())
    return int(value)


def empty_metric_state() -> dict:
    return {
        "n": 0,
        "sum_abs": 0.0,
        "sum_sq": 0.0,
        "sum_l2": 0.0,
        "sum_abs_per_dim": None,
        "sum_sq_per_dim": None,
    }


def select_dims(tensor: torch.Tensor, dims: list[int] | None) -> torch.Tensor:
    if dims is None:
        return tensor
    index = torch.tensor(dims, dtype=torch.long)
    return tensor.index_select(0, index)


def update_metric_state(state: dict, pred: torch.Tensor, target: torch.Tensor, dims: list[int] | None) -> None:
    pred = select_dims(pred, dims)
    target = select_dims(target, dims)
    diff = pred.float() - target.float()
    abs_diff = diff.abs()
    sq_diff = diff.pow(2)

    state["n"] += 1
    state["sum_abs"] += abs_diff.mean().item()
    state["sum_sq"] += sq_diff.mean().item()
    state["sum_l2"] += torch.linalg.vector_norm(diff).item()

    if state["sum_abs_per_dim"] is None:
        state["sum_abs_per_dim"] = torch.zeros_like(abs_diff)
        state["sum_sq_per_dim"] = torch.zeros_like(sq_diff)
    state["sum_abs_per_dim"] += abs_diff
    state["sum_sq_per_dim"] += sq_diff


def finalize_metrics(state: dict) -> dict:
    if state["n"] == 0:
        raise ValueError("No frames were evaluated.")
    per_dim_l1 = (state["sum_abs_per_dim"] / state["n"]).tolist()
    per_dim_mse = (state["sum_sq_per_dim"] / state["n"]).tolist()
    return {
        "frames": state["n"],
        "action_l1_error": state["sum_abs"] / state["n"],
        "action_mse": state["sum_sq"] / state["n"],
        "action_l2_error": state["sum_l2"] / state["n"],
        "action_l1_per_dim": per_dim_l1,
        "action_mse_per_dim": per_dim_mse,
    }


def evaluate_model(
    name: str,
    checkpoint: Path,
    dataset: LeRobotDataset,
    device: str,
    max_frames: int,
    dims: list[int] | None,
) -> dict:
    policy_dir = resolve_policy_dir(checkpoint)
    policy = ACTPolicy.from_pretrained(policy_dir, local_files_only=True)
    policy.to(device)
    policy.eval()

    metrics = empty_metric_state()
    last_episode = None
    n_frames = min(max_frames, len(dataset))
    pbar = tqdm(range(n_frames), desc=f"eval {name}")

    with torch.no_grad():
        for idx in pbar:
            item = dataset[idx]
            episode = item_episode_index(item)
            if episode is not None and episode != last_episode:
                policy.reset()
                last_episode = episode

            target = item.get("action")
            if target is None:
                target = item.get("actions")
            if target is None:
                raise KeyError("Dataset item contains neither 'action' nor 'actions'.")

            batch = to_device_batch(item, device)
            pred = policy.select_action(batch)
            pred = pred.squeeze(0).detach().cpu().float()
            target = target.detach().cpu().float()
            update_metric_state(metrics, pred, target, dims)

            if metrics["n"] % 100 == 0:
                pbar.set_postfix(action_l1=metrics["sum_abs"] / metrics["n"])

    row = {
        "model": name,
        "checkpoint": str(policy_dir),
        "evaluated_dims": "all" if dims is None else " ".join(str(dim) for dim in dims),
    }
    row.update(finalize_metrics(metrics))
    return row


def main() -> None:
    args = parse_args()
    models = [parse_model(value) for value in args.model]
    dataset = LeRobotDataset(repo_id=args.repo_id, root=args.env_d_root)

    rows = [
        evaluate_model(name, checkpoint, dataset, args.device, args.max_frames, args.dims)
        for name, checkpoint in models
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.l1_only:
        fieldnames = ["model", "checkpoint", "evaluated_dims", "frames", "action_l1_error", "action_l1_per_dim"]
    else:
        fieldnames = [
            "model",
            "checkpoint",
            "evaluated_dims",
            "frames",
            "action_l1_error",
            "action_mse",
            "action_l2_error",
            "action_l1_per_dim",
            "action_mse_per_dim",
        ]
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for row in rows:
        if args.l1_only:
            print(f"{row['model']}: L1={row['action_l1_error']:.6f} frames={row['frames']}")
        else:
            print(
                f"{row['model']}: "
                f"L1={row['action_l1_error']:.6f} "
                f"MSE={row['action_mse']:.6f} "
                f"L2={row['action_l2_error']:.6f} "
                f"frames={row['frames']}"
            )
        selected_dim_names = args.dim_names if args.dims is None else [args.dim_names[dim] for dim in args.dims]
        dim_names = selected_dim_names[: len(row["action_l1_per_dim"])]
        for dim_name, value in zip(dim_names, row["action_l1_per_dim"]):
            print(f"  {dim_name}: {value:.6f}")
    print(f"Wrote {args.out}")
    print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
