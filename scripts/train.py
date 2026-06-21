#!/usr/bin/env python3
"""Run a LeRobot ACT training job from a small YAML config."""

from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to train YAML config.")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without running it.")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return cfg


def cli_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def build_lerobot_args(args_dict: dict[str, Any]) -> list[str]:
    cli_args: list[str] = []
    for key, value in args_dict.items():
        rendered = cli_value(value)
        if rendered is None:
            continue
        cli_args.append(f"--{key}={rendered}")
    return cli_args


def write_command_log(path: str | None, command: list[str]) -> None:
    if not path:
        return
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(shlex.join(command) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    train_cfg = cfg.get("train", {})
    entrypoint = train_cfg.get("entrypoint", "lerobot-train")
    command = shlex.split(entrypoint)
    command.extend(build_lerobot_args(cfg.get("lerobot_args", {})))

    write_command_log(cfg.get("experiment", {}).get("command_log"), command)

    print(shlex.join(command))
    if args.dry_run:
        return

    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
