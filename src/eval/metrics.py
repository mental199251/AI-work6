"""目标检测核心指标：IoU、Precision、Recall、AP、mAP。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.dataset.dataset_stats import image_path_to_label_path
from src.dataset.voc_classes import VOC_CLASSES


@dataclass
class Box:
    image_id: str
    cls: int
    xyxy: tuple[float, float, float, float]
    conf: float = 1.0


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union


def yolo_to_xyxy(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    cx, cy, bw, bh = x * img_w, y * img_h, w * img_w, h * img_h
    return cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2


def load_gt_boxes(image_path: str | Path) -> list[Box]:
    from PIL import Image

    image_path = Path(image_path)
    with Image.open(image_path) as im:
        img_w, img_h = im.size
    label_path = image_path_to_label_path(image_path)
    boxes: list[Box] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = line.split()
        boxes.append(Box(image_id=image_path.stem, cls=int(cls), xyxy=yolo_to_xyxy(float(x), float(y), float(w), float(h), img_w, img_h)))
    return boxes


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """使用 VOC/COCO 常见的 PR 包络积分方式计算 AP。"""
    if recall.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_predictions(gt_boxes: list[Box], pred_boxes: list[Box], iou_thr: float, report_conf: float = 0.25) -> dict:
    gt_by_cls_img: dict[int, dict[str, list[Box]]] = defaultdict(lambda: defaultdict(list))
    for gt in gt_boxes:
        gt_by_cls_img[gt.cls][gt.image_id].append(gt)

    ap_by_class: dict[str, float] = {}
    total_tp = total_fp = total_fn = 0

    for cls_id, cls_name in enumerate(VOC_CLASSES):
        cls_preds = sorted([p for p in pred_boxes if p.cls == cls_id], key=lambda b: b.conf, reverse=True)
        n_gt = sum(len(v) for v in gt_by_cls_img[cls_id].values())
        matched: dict[str, set[int]] = defaultdict(set)
        tp, fp = [], []

        for pred in cls_preds:
            gts = gt_by_cls_img[cls_id].get(pred.image_id, [])
            best_iou, best_idx = 0.0, -1
            for idx, gt in enumerate(gts):
                if idx in matched[pred.image_id]:
                    continue
                iou = bbox_iou(pred.xyxy, gt.xyxy)
                if iou > best_iou:
                    best_iou, best_idx = iou, idx
            if best_iou >= iou_thr and best_idx >= 0:
                matched[pred.image_id].add(best_idx)
                tp.append(1.0)
                fp.append(0.0)
            else:
                tp.append(0.0)
                fp.append(1.0)

        if n_gt == 0:
            ap_by_class[cls_name] = 0.0
        else:
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recall = tp_cum / (n_gt + 1e-12)
            precision = tp_cum / (tp_cum + fp_cum + 1e-12)
            ap_by_class[cls_name] = compute_ap(recall, precision)

        # 固定置信度下的 P/R，用于 IoU 阈值对比表。
        kept = [p for p in cls_preds if p.conf >= report_conf]
        matched_report: dict[str, set[int]] = defaultdict(set)
        cls_tp = cls_fp = 0
        for pred in kept:
            gts = gt_by_cls_img[cls_id].get(pred.image_id, [])
            best_iou, best_idx = 0.0, -1
            for idx, gt in enumerate(gts):
                if idx in matched_report[pred.image_id]:
                    continue
                iou = bbox_iou(pred.xyxy, gt.xyxy)
                if iou > best_iou:
                    best_iou, best_idx = iou, idx
            if best_iou >= iou_thr and best_idx >= 0:
                matched_report[pred.image_id].add(best_idx)
                cls_tp += 1
            else:
                cls_fp += 1
        cls_fn = max(0, n_gt - cls_tp)
        total_tp += cls_tp
        total_fp += cls_fp
        total_fn += cls_fn

    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    return {
        "iou_threshold": iou_thr,
        "report_conf": report_conf,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "map": float(np.mean(list(ap_by_class.values()))),
        "ap_by_class": ap_by_class,
    }
