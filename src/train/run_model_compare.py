"""训练并比较 YOLO11n/s/m 的模型大小、速度与精度。"""
from __future__ import annotations

import argparse
import csv
import tempfile
import time
from pathlib import Path

import yaml

from src.train.train_yolo import train_from_config
from src.eval.eval_ultralytics import eval_model
from src.utils.io import load_yaml, resolve_path


def model_tag(model_name: str) -> str:
    return Path(model_name).stem.replace(".", "_")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_compare.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-train", action="store_true", help="只评估已有 best.pt")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    rows = []
    for model_name in cfg["models"]:
        tag = model_tag(model_name)
        train_cfg = dict(cfg["common"])
        train_cfg.update({
            "name": f"compare_{tag}",
            "model": model_name,
            "data": cfg["data"],
            "project": cfg["project"],
        })
        if args.device:
            train_cfg["device"] = args.device

        save_dir = resolve_path(cfg["project"]) / f"compare_{tag}"
        best_pt = save_dir / "weights" / "best.pt"
        train_meta = {"elapsed_seconds": None, "save_dir": str(save_dir)}
        if not args.skip_train:
            with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
                yaml.safe_dump(train_cfg, f, allow_unicode=True, sort_keys=False)
                temp_cfg = f.name
            train_meta = train_from_config(temp_cfg)
            best_pt = Path(train_meta["save_dir"]) / "weights" / "best.pt"

        eval_row = eval_model(weights=str(best_pt), data=cfg["data"], split="test", device=args.device, out_json=save_dir / "eval_test.json")
        size_mb = best_pt.stat().st_size / 1024 / 1024 if best_pt.exists() else None
        row = {
            "model": model_name,
            "weights": str(best_pt),
            "size_mb": size_mb,
            "train_seconds": train_meta.get("elapsed_seconds"),
            **eval_row,
        }
        rows.append(row)

    out_csv = resolve_path("outputs/tables/model_compare_results.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] {out_csv}")


if __name__ == "__main__":
    main()
