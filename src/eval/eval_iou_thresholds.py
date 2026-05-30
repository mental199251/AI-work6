"""按自定义“预测框-真实框匹配 IoU 阈值”重算 P/R/mAP。

注意：这里的 IoU=0.3/0.5/0.7 是评价匹配阈值，不是 NMS 阈值。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tqdm import tqdm

from src.eval.metrics import Box, evaluate_predictions, load_gt_boxes
from src.utils.io import load_lines, resolve_path, save_json


def predict_boxes(weights: str, image_paths: list[str], imgsz: int, conf: float, device: str | None) -> list[Box]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("请先安装依赖：pip install -r requirements.txt") from exc

    model = YOLO(str(resolve_path(weights)))
    kwargs = {"source": image_paths, "imgsz": imgsz, "conf": conf, "stream": True, "verbose": False}
    if device:
        kwargs["device"] = device
    preds: list[Box] = []
    for result in tqdm(model.predict(**kwargs), total=len(image_paths), desc="predict"):
        image_id = Path(result.path).stem
        if result.boxes is None or len(result.boxes) == 0:
            continue
        xyxy = result.boxes.xyxy.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        for box, c, s in zip(xyxy, cls, confs):
            preds.append(Box(image_id=image_id, cls=int(c), xyxy=tuple(float(x) for x in box), conf=float(s)))
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", default="data/splits/test.txt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--pred-conf", type=float, default=0.001, help="用于 AP 的最低预测置信度")
    parser.add_argument("--report-conf", type=float, default=0.25, help="报告 P/R 时采用的固定置信度")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-csv", default="outputs/tables/iou_threshold_results.csv")
    parser.add_argument("--out-json", default="outputs/tables/iou_threshold_results.json")
    args = parser.parse_args()

    image_paths = load_lines(args.split)
    gt_boxes: list[Box] = []
    for p in tqdm(image_paths, desc="load gt"):
        gt_boxes.extend(load_gt_boxes(p))
    pred_boxes = predict_boxes(args.weights, image_paths, args.imgsz, args.pred_conf, args.device)

    results = [evaluate_predictions(gt_boxes, pred_boxes, thr, args.report_conf) for thr in args.thresholds]
    save_json(results, args.out_json)

    out_csv = resolve_path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["iou_threshold", "report_conf", "tp", "fp", "fn", "precision", "recall", "map"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in fieldnames})
    print(f"[done] {out_csv}")


if __name__ == "__main__":
    main()
