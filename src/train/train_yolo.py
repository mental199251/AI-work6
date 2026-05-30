"""统一 YOLO11 训练入口。"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from src.utils.io import load_yaml, resolve_path, save_json
from src.utils.seed import set_seed


TRAIN_KEYS = {
    "data", "epochs", "imgsz", "batch", "optimizer", "lr0", "seed", "workers", "patience", "exist_ok",
    "mosaic", "mixup", "copy_paste", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
    "fliplr", "flipud", "device", "cache", "close_mosaic", "weight_decay", "momentum", "warmup_epochs",
}


def normalize_args(cfg: dict[str, Any]) -> dict[str, Any]:
    args = {k: v for k, v in cfg.items() if k in TRAIN_KEYS and v is not None}
    if "data" in args:
        args["data"] = str(resolve_path(args["data"]))
    if "project" in cfg:
        args["project"] = str(resolve_path(cfg["project"]))
    if "name" in cfg:
        args["name"] = cfg["name"]
    return args


def train_from_config(config_path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})

    set_seed(int(cfg.get("seed", 42)))

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("请先安装依赖：pip install -r requirements.txt") from exc

    model_name = cfg.get("model", "yolo11n.pt")
    args = normalize_args(cfg)

    print(f"[train] model={model_name}")
    print(f"[train] args={args}")
    start = time.time()
    model = YOLO(model_name)
    results = model.train(**args)
    elapsed = time.time() - start

    save_dir = Path(getattr(results, "save_dir", args.get("project", "runs")))
    meta = {
        "config": str(resolve_path(config_path)),
        "model": model_name,
        "elapsed_seconds": elapsed,
        "elapsed_hours": elapsed / 3600,
        "train_args": args,
        "save_dir": str(save_dir),
    }
    save_json(meta, save_dir / "train_meta.json")
    print(f"[done] 训练完成，用时 {elapsed/3600:.2f} 小时，结果目录：{save_dir}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default=None, help="如 0 / cpu；覆盖配置文件")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    args = parser.parse_args()
    train_from_config(args.config, {"device": args.device, "epochs": args.epochs, "batch": args.batch})


if __name__ == "__main__":
    main()
