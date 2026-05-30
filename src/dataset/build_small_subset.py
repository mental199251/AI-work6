"""从 VOC2007 trainval 构建类别相对均衡的小样本子集。"""
from __future__ import annotations

import argparse
import random
from collections import Counter

import numpy as np

from src.dataset.dataset_stats import count_split, save_counts_csv
from src.dataset.voc_classes import VOC_CLASSES
from src.utils.io import load_lines, save_json, save_yaml, write_lines, resolve_path


def greedy_balanced_sample(split_file: str, sample_size: int, seed: int) -> tuple[list[str], dict]:
    rng = random.Random(seed)
    image_paths = load_lines(split_file)
    full_counts, per_image = count_split(split_file)
    id_to_path = {resolve_path(p).stem: p for p in image_paths}

    avg_labels_per_img = max(1.0, sum(full_counts.values()) / max(1, len(image_paths)))
    expected_total_labels = avg_labels_per_img * sample_size
    full_vec = np.array([full_counts.get(name, 0) for name in VOC_CLASSES], dtype=float)
    proportions = full_vec / max(1.0, full_vec.sum())
    # 每类至少希望出现 1 个目标；稀有类会被贪心策略优先补足。
    target_vec = np.maximum(1.0, proportions * expected_total_labels)

    candidates = list(per_image.keys())
    rng.shuffle(candidates)
    selected: list[str] = []
    selected_set: set[str] = set()
    selected_vec = np.zeros(len(VOC_CLASSES), dtype=float)

    # 为了速度，每轮只评估一个随机候选池；VOC2007 很小，也足够稳定。
    while len(selected) < sample_size and len(selected_set) < len(candidates):
        remaining = [x for x in candidates if x not in selected_set]
        pool = remaining if len(remaining) <= 512 else rng.sample(remaining, 512)
        deficit = np.maximum(0.0, target_vec - selected_vec)

        best_id = None
        best_score = -1e18
        for image_id in pool:
            vec = np.array(per_image[image_id], dtype=float)
            if vec.sum() == 0:
                score = -1.0
            else:
                # 奖励补足缺口，轻微惩罚已经过量的类别。
                gain = float(np.dot(vec, deficit / (target_vec + 1e-9)))
                overflow = float(np.dot(vec, np.maximum(0.0, selected_vec - target_vec) / (target_vec + 1e-9)))
                score = gain - 0.2 * overflow + rng.random() * 1e-6
            if score > best_score:
                best_score = score
                best_id = image_id

        if best_id is None:
            break
        selected_set.add(best_id)
        selected.append(id_to_path[best_id])
        selected_vec += np.array(per_image[best_id], dtype=float)

    report = {
        "seed": seed,
        "sample_size": sample_size,
        "selected_images": len(selected),
        "full_class_counts": {name: int(full_counts.get(name, 0)) for name in VOC_CLASSES},
        "small_class_counts": {name: int(v) for name, v in zip(VOC_CLASSES, selected_vec.tolist())},
    }
    return selected, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-split", default="data/splits/full_trainval.txt")
    parser.add_argument("--size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-split", default="data/splits/small_400.txt")
    parser.add_argument("--out-yaml", default="data/yolo/voc2007_small400.yaml")
    args = parser.parse_args()

    selected, report = greedy_balanced_sample(args.full_split, args.size, args.seed)
    write_lines(selected, args.out_split)
    save_json(report, "data/statistics/subset_sampling_report.json")

    small_counts, _ = count_split(args.out_split)
    full_counts, _ = count_split(args.full_split)
    save_counts_csv(small_counts, "data/statistics/class_counts_small.csv")
    save_counts_csv(full_counts, "data/statistics/class_counts_full.csv")

    save_yaml(
        {
            "path": str(resolve_path("data/yolo")),
            "train": str(resolve_path(args.out_split)),
            "val": str(resolve_path("data/splits/test.txt")),
            "test": str(resolve_path("data/splits/test.txt")),
            "nc": len(VOC_CLASSES),
            "names": {i: name for i, name in enumerate(VOC_CLASSES)},
        },
        args.out_yaml,
    )
    print(f"[done] 小样本划分：{args.out_split}，共 {len(selected)} 张")


if __name__ == "__main__":
    main()
