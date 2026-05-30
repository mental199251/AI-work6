"""调用 Ultralytics 官方 val 流程评估模型。"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.utils.io import resolve_path, save_json


def _safe_float(x: Any) -> float | None:
    try:
        return float(x)
    except Exception:
        return None


def eval_model(
    weights: str,
    data: str,
    split: str = "test",
    imgsz: int = 640,
    batch: int = 16,
    device: str | None = None,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("请先安装依赖：pip install -r requirements.txt") from exc

    weights_path = resolve_path(weights)
    data_path = resolve_path(data)
    model = YOLO(str(weights_path))
    kwargs = {"data": str(data_path), "split": split, "imgsz": imgsz, "batch": batch}
    if device:
        kwargs["device"] = device
    metrics = model.val(**kwargs)
    box = getattr(metrics, "box", None)
    speed = getattr(metrics, "speed", {}) or {}
    row = {
        "weights": str(weights_path),
        "data": str(data_path),
        "split": split,
        "precision": _safe_float(getattr(box, "mp", None)),
        "recall": _safe_float(getattr(box, "mr", None)),
        "map50": _safe_float(getattr(box, "map50", None)),
        "map50_95": _safe_float(getattr(box, "map", None)),
        "speed_preprocess_ms": _safe_float(speed.get("preprocess") if isinstance(speed, dict) else None),
        "speed_inference_ms": _safe_float(speed.get("inference") if isinstance(speed, dict) else None),
        "speed_postprocess_ms": _safe_float(speed.get("postprocess") if isinstance(speed, dict) else None),
    }
    if out_json:
        save_json(row, out_json)
    print(row)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="outputs/tables/eval_ultralytics.json")
    args = parser.parse_args()
    eval_model(args.weights, args.data, args.split, args.imgsz, args.batch, args.device, args.out)


if __name__ == "__main__":
    main()
