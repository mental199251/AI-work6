"""根据 outputs/tables 中的 CSV 生成报告图表。"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.utils.io import ensure_dir, resolve_path


def save_bar(df: pd.DataFrame, x: str, ys: list[str], title: str, out: Path) -> None:
    ax = df.plot(x=x, y=ys, kind="bar", figsize=(8, 5))
    ax.set_title(title)
    ax.set_ylabel("score")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", default="outputs/tables")
    parser.add_argument("--out-dir", default="outputs/figures")
    args = parser.parse_args()

    tables = resolve_path(args.tables)
    out_dir = ensure_dir(args.out_dir)

    model_csv = tables / "model_compare_results.csv"
    if model_csv.exists():
        df = pd.read_csv(model_csv)
        if {"model", "map50", "map50_95"}.issubset(df.columns):
            save_bar(df, "model", ["map50", "map50_95"], "YOLO11 Model Comparison", out_dir / "model_compare_map.png")
        if {"model", "size_mb"}.issubset(df.columns):
            ax = df.plot(x="model", y="size_mb", kind="bar", figsize=(7, 4), legend=False)
            ax.set_title("Model Size Comparison")
            ax.set_ylabel("MB")
            plt.tight_layout()
            plt.savefig(out_dir / "model_compare_size.png", dpi=200)
            plt.close()

    iou_csv = tables / "iou_threshold_results.csv"
    if iou_csv.exists():
        df = pd.read_csv(iou_csv)
        ax = df.plot(x="iou_threshold", y=["precision", "recall", "map"], marker="o", figsize=(8, 5))
        ax.set_title("Metrics under Different IoU Thresholds")
        ax.set_ylabel("score")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "iou_threshold_metrics.png", dpi=200)
        plt.close()

    print(f"[done] figures -> {out_dir}")


if __name__ == "__main__":
    main()
