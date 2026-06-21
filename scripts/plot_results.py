#!/usr/bin/env python3
"""Plot training curves and zero-shot evaluation summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_curve(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Curve must use NAME=CSV_PATH format.")
    name, path = value.split("=", 1)
    return name, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curve", action="append", type=parse_curve, default=[], help="Training curve NAME=CSV.")
    parser.add_argument("--metric", default="train/l1_loss", help="Metric column to plot.")
    parser.add_argument("--x", default="step", help="X-axis column.")
    parser.add_argument("--eval-csv", type=Path, help="CSV with model, success_rate/action_l1_error columns.")
    parser.add_argument("--out", required=True, type=Path, help="Output figure path.")
    return parser.parse_args()


def plot_curves(curves: list[tuple[str, Path]], metric: str, x_col: str, out: Path) -> None:
    plt.figure(figsize=(7, 4.2))
    for name, path in curves:
        df = pd.read_csv(path)
        if x_col not in df.columns:
            raise KeyError(f"{path} does not contain x column: {x_col}")
        if metric not in df.columns:
            raise KeyError(f"{path} does not contain metric column: {metric}")
        plt.plot(df[x_col], df[metric], label=name, linewidth=2)

    plt.xlabel(x_col)
    plt.ylabel(metric)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)


def plot_eval_summary(csv_path: Path, out: Path) -> None:
    df = pd.read_csv(csv_path)
    if "model" not in df.columns:
        raise KeyError(f"{csv_path} must contain a model column.")

    metric = "success_rate" if "success_rate" in df.columns else "action_l1_error"
    if metric not in df.columns:
        raise KeyError(f"{csv_path} must contain success_rate or action_l1_error.")

    plot_df = df.dropna(subset=[metric]).copy()
    plot_df[metric] = pd.to_numeric(plot_df[metric], errors="coerce")
    plot_df = plot_df.dropna(subset=[metric])
    if plot_df.empty:
        raise ValueError(f"No numeric values found in {csv_path}:{metric}")

    plt.figure(figsize=(6, 4))
    plt.bar(plot_df["model"], plot_df[metric], color=["#4C78A8", "#F58518"][: len(plot_df)])
    plt.ylabel(metric)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)


def main() -> None:
    args = parse_args()
    if args.curve:
        plot_curves(args.curve, args.metric, args.x, args.out)
    elif args.eval_csv:
        plot_eval_summary(args.eval_csv, args.out)
    else:
        raise SystemExit("Provide either --curve or --eval-csv.")
    print(f"Wrote figure: {args.out}")


if __name__ == "__main__":
    main()
