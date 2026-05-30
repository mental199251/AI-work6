"""绘制 GT 与预测框对比图。"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.dataset.voc_classes import ID_TO_CLASS
from src.eval.metrics import load_gt_boxes
from src.utils.io import ensure_dir, load_lines, resolve_path


def draw_box(draw: ImageDraw.ImageDraw, box, text: str, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = box
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
    text_bbox = draw.textbbox((x1, y1), text)
    draw.rectangle(text_bbox, fill=color)
    draw.text((x1, y1), text, fill=(255, 255, 255))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", default="data/splits/test.txt")
    parser.add_argument("--num", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-dir", default="outputs/predictions/gt_pred")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("请先安装依赖：pip install -r requirements.txt") from exc

    image_paths = load_lines(args.split)
    rng = random.Random(args.seed)
    chosen = rng.sample(image_paths, min(args.num, len(image_paths)))
    out_dir = ensure_dir(args.out_dir)
    model = YOLO(str(resolve_path(args.weights)))

    pred_kwargs = {"source": chosen, "imgsz": args.imgsz, "conf": args.conf, "stream": True, "verbose": False}
    if args.device:
        pred_kwargs["device"] = args.device

    for result in model.predict(**pred_kwargs):
        img_path = Path(result.path)
        img = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)

        # GT: 绿色；Pred: 红色。
        for gt in load_gt_boxes(img_path):
            draw_box(draw, gt.xyxy, f"GT:{ID_TO_CLASS[gt.cls]}", (30, 160, 70))

        if result.boxes is not None:
            xyxy = result.boxes.xyxy.cpu().numpy()
            cls = result.boxes.cls.cpu().numpy().astype(int)
            conf = result.boxes.conf.cpu().numpy()
            for box, c, s in zip(xyxy, cls, conf):
                draw_box(draw, tuple(float(x) for x in box), f"Pred:{ID_TO_CLASS[int(c)]} {float(s):.2f}", (220, 50, 50))

        out_path = out_dir / f"{img_path.stem}_gt_pred.jpg"
        img.save(out_path, quality=95)
        print(f"[save] {out_path}")


if __name__ == "__main__":
    main()
