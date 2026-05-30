"""将 VOC2007 XML 标注转换为 Ultralytics YOLO 数据结构。"""
from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from src.dataset.voc_classes import CLASS_TO_ID, VOC_CLASSES
from src.utils.io import ensure_dir, save_json, save_yaml, write_lines, resolve_path


def voc_box_to_yolo(size: tuple[int, int], box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """VOC 绝对坐标转换为 YOLO 归一化中心点格式。"""
    width, height = size
    xmin, ymin, xmax, ymax = box
    # VOC 标注为 1-based 习惯，这里按实际像素边界裁剪后计算。
    xmin = max(0.0, min(xmin, width - 1))
    xmax = max(0.0, min(xmax, width - 1))
    ymin = max(0.0, min(ymin, height - 1))
    ymax = max(0.0, min(ymax, height - 1))
    x_center = ((xmin + xmax) / 2.0) / width
    y_center = ((ymin + ymax) / 2.0) / height
    box_w = (xmax - xmin) / width
    box_h = (ymax - ymin) / height
    return x_center, y_center, box_w, box_h


def parse_xml(xml_path: Path, keep_difficult: bool = True) -> tuple[list[str], Counter]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))

    lines: list[str] = []
    counts: Counter = Counter()
    for obj in root.findall("object"):
        name = obj.findtext("name")
        difficult = int(obj.findtext("difficult", default="0"))
        if name not in CLASS_TO_ID:
            continue
        if difficult and not keep_difficult:
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin"))
        ymin = float(bnd.findtext("ymin"))
        xmax = float(bnd.findtext("xmax"))
        ymax = float(bnd.findtext("ymax"))
        x, y, w, h = voc_box_to_yolo((width, height), (xmin, ymin, xmax, ymax))
        if w <= 0 or h <= 0:
            continue
        cls_id = CLASS_TO_ID[name]
        lines.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        counts[name] += 1
    return lines, counts


def link_or_copy(src: Path, dst: Path, copy_images: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if copy_images:
        shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def convert_split(voc_dir: Path, out_dir: Path, split_name: str, copy_images: bool, keep_difficult: bool) -> dict:
    ids_path = voc_dir / "ImageSets" / "Main" / f"{split_name}.txt"
    image_ids = [x.strip() for x in ids_path.read_text().splitlines() if x.strip()]

    image_out_dir = out_dir / "images" / split_name
    label_out_dir = out_dir / "labels" / split_name
    ensure_dir(image_out_dir)
    ensure_dir(label_out_dir)

    split_lines: list[str] = []
    class_counter: Counter = Counter()
    empty_labels = 0

    for image_id in tqdm(image_ids, desc=f"convert {split_name}"):
        src_img = voc_dir / "JPEGImages" / f"{image_id}.jpg"
        src_xml = voc_dir / "Annotations" / f"{image_id}.xml"
        dst_img = image_out_dir / f"{image_id}.jpg"
        dst_label = label_out_dir / f"{image_id}.txt"

        yolo_lines, counts = parse_xml(src_xml, keep_difficult=keep_difficult)
        dst_label.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        link_or_copy(src_img, dst_img, copy_images=copy_images)
        # 注意：dst_img 是指向 raw 的软链接，不能用 .resolve()（会穿透到 raw 路径，
        # 导致 dataset_check / YOLO 无法由 images 路径映射到 labels）。
        split_lines.append(str(dst_img.absolute()))
        class_counter.update(counts)
        if not yolo_lines:
            empty_labels += 1

    write_lines(split_lines, f"data/splits/{'full_trainval' if split_name == 'trainval' else split_name}.txt")
    return {
        "split": split_name,
        "num_images": len(image_ids),
        "empty_labels": empty_labels,
        "class_counts": dict(class_counter),
    }


def write_dataset_yaml(out_dir: Path) -> None:
    names = {i: name for i, name in enumerate(VOC_CLASSES)}
    save_yaml(
        {
            "path": str(out_dir.resolve()),
            "train": str(resolve_path("data/splits/full_trainval.txt")),
            "val": str(resolve_path("data/splits/test.txt")),
            "test": str(resolve_path("data/splits/test.txt")),
            "nc": len(VOC_CLASSES),
            "names": names,
        },
        out_dir / "voc2007_full.yaml",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc-dir", default="data/raw/VOCdevkit/VOC2007", help="VOC2007 根目录")
    parser.add_argument("--out-dir", default="data/yolo", help="YOLO 数据输出目录")
    parser.add_argument("--copy-images", action="store_true", help="复制图片而不是创建软链接")
    parser.add_argument("--drop-difficult", action="store_true", help="丢弃 difficult=1 的目标")
    args = parser.parse_args()

    voc_dir = resolve_path(args.voc_dir)
    out_dir = ensure_dir(args.out_dir)
    if not voc_dir.exists():
        raise FileNotFoundError(f"找不到 VOC2007 目录：{voc_dir}")

    reports = []
    for split in ["trainval", "test"]:
        reports.append(convert_split(voc_dir, out_dir, split, args.copy_images, not args.drop_difficult))
    write_dataset_yaml(out_dir)
    save_json(reports, "data/statistics/voc_to_yolo_report.json")
    print("[done] 已生成 data/yolo/voc2007_full.yaml 与 split 文件")


if __name__ == "__main__":
    main()
