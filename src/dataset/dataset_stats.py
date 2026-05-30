"""统计 YOLO 数据集中各类别目标数量。"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from src.dataset.voc_classes import ID_TO_CLASS, VOC_CLASSES
from src.utils.io import load_lines, resolve_path


def image_path_to_label_path(image_path: str | Path) -> Path:
    p = Path(image_path)
    parts = list(p.parts)
    try:
        idx = parts.index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    except ValueError:
        # 兜底：只替换路径字符串中的 /images/
        return Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt")


def count_split(split_file: str | Path) -> tuple[Counter, dict[str, list[int]]]:
    counts: Counter = Counter()
    per_image: dict[str, list[int]] = {}
    for image_path in load_lines(split_file):
        label_path = image_path_to_label_path(image_path)
        image_counts = [0] * len(VOC_CLASSES)
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cls_id = int(line.split()[0])
                counts[ID_TO_CLASS[cls_id]] += 1
                image_counts[cls_id] += 1
        per_image[Path(image_path).stem] = image_counts
    return counts, per_image


def save_counts_csv(counts: Counter, out_csv: str | Path) -> None:
    out = resolve_path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "count"])
        for idx, name in enumerate(VOC_CLASSES):
            writer.writerow([idx, name, counts.get(name, 0)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, help="图片路径列表 txt")
    parser.add_argument("--out", required=True, help="统计输出 CSV")
    args = parser.parse_args()
    counts, _ = count_split(args.split)
    save_counts_csv(counts, args.out)
    print(f"[done] {args.out}")


if __name__ == "__main__":
    main()
