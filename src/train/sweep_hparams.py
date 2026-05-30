"""小范围超参数搜索。"""
from __future__ import annotations

import argparse
import csv
import itertools
import tempfile
from pathlib import Path

import yaml

from src.train.train_yolo import train_from_config
from src.eval.eval_ultralytics import eval_model
from src.utils.io import load_yaml, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hparam_sweep.yaml")
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    base = cfg["base"]
    grid = cfg["grid"]
    keys = list(grid.keys())
    combos = [dict(zip(keys, values)) for values in itertools.product(*[grid[k] for k in keys])]
    max_trials = args.max_trials if args.max_trials is not None else cfg.get("max_trials", len(combos))

    rows = []
    for idx, combo in enumerate(combos[:max_trials], start=1):
        train_cfg = dict(base)
        train_cfg.update(combo)
        train_cfg["project"] = cfg["project"]
        train_cfg["name"] = "trial_" + "_".join(f"{k}{v}" for k, v in combo.items()).replace(".", "p")
        if args.device:
            train_cfg["device"] = args.device
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            yaml.safe_dump(train_cfg, f, allow_unicode=True, sort_keys=False)
            temp_cfg = f.name
        print(f"[trial {idx}/{max_trials}] {combo}")
        meta = train_from_config(temp_cfg)
        best_pt = Path(meta["save_dir"]) / "weights" / "best.pt"
        metrics = eval_model(weights=str(best_pt), data=train_cfg["data"], split="test", device=args.device, out_json=Path(meta["save_dir"]) / "eval_test.json")
        rows.append({**combo, "name": train_cfg["name"], "train_seconds": meta["elapsed_seconds"], **metrics})

    out_csv = resolve_path("outputs/tables/hparam_results.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] {out_csv}")


if __name__ == "__main__":
    main()
