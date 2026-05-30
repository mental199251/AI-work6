"""从 runs 目录收集常用实验指标，生成报告表格草稿。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.utils.io import resolve_path


def find_eval_jsons(root: Path) -> list[Path]:
    return sorted(root.glob("**/eval_test.json"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="outputs/tables/all_eval_results.csv")
    args = parser.parse_args()

    rows = []
    for path in find_eval_jsons(resolve_path(args.runs)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        data["run_dir"] = str(path.parent)
        rows.append(data)

    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row.keys()}) if rows else ["run_dir"]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] 收集 {len(rows)} 条结果 -> {out}")


if __name__ == "__main__":
    main()
