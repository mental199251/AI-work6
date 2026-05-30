"""YOLO 数据完整性检查。"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.dataset.dataset_stats import image_path_to_label_path
from src.dataset.voc_classes import VOC_CLASSES
from src.utils.io import load_lines, save_json


def check_label_line(line: str) -> str | None:
    parts = line.split()
    if len(parts) != 5:
        return "标签列数不是 5"
    try:
        cls_id = int(parts[0])
        vals = [float(x) for x in parts[1:]]
    except ValueError:
        return "标签包含非数字"
    if cls_id < 0 or cls_id >= len(VOC_CLASSES):
        return f"类别 id 越界：{cls_id}"
    if any(v < 0 or v > 1 for v in vals):
        return f"坐标未归一化或越界：{vals}"
    if vals[2] <= 0 or vals[3] <= 0:
        return f"框宽高非法：{vals}"
    return None


def check_split(split_file: str) -> dict:
    image_paths = load_lines(split_file)
    report = {
        "split_file": split_file,
        "num_images": len(image_paths),
        "missing_images": [],
        "missing_labels": [],
        "bad_labels": [],
        "empty_labels": 0,
    }
    for image_path in image_paths:
        img = Path(image_path)
        label = image_path_to_label_path(img)
        if not img.exists():
            report["missing_images"].append(str(img))
        if not label.exists():
            report["missing_labels"].append(str(label))
            continue
        lines = [x for x in label.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not lines:
            report["empty_labels"] += 1
        for line_no, line in enumerate(lines, start=1):
            err = check_label_line(line)
            if err:
                report["bad_labels"].append({"file": str(label), "line": line_no, "error": err})
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["data/splits/full_trainval.txt", "data/splits/small_400.txt", "data/splits/test.txt"])
    parser.add_argument("--out", default="data/statistics/dataset_check_report.json")
    args = parser.parse_args()

    reports = [check_split(split) for split in args.splits]
    save_json(reports, args.out)
    has_error = any(r["missing_images"] or r["missing_labels"] or r["bad_labels"] for r in reports)
    for r in reports:
        print(f"[{r['split_file']}] images={r['num_images']} empty={r['empty_labels']} missing_img={len(r['missing_images'])} missing_label={len(r['missing_labels'])} bad={len(r['bad_labels'])}")
    if has_error:
        raise SystemExit("数据检查发现错误，请查看报告。")
    print("[done] 数据检查通过")


if __name__ == "__main__":
    main()
