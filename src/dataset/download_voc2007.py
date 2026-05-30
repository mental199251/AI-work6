"""下载并解压 PASCAL VOC2007 trainval/test。

服务器上运行示例：
    python -m src.dataset.download_voc2007 --root data/raw
"""
from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

from tqdm import tqdm

from src.utils.io import ensure_dir, resolve_path

URLS = {
    "trainval": "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
    "test": "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar",
}


class _Progress:
    def __init__(self, desc: str):
        self.pbar: tqdm | None = None
        self.desc = desc

    def __call__(self, block_num: int, block_size: int, total_size: int):
        if self.pbar is None:
            self.pbar = tqdm(total=total_size, unit="B", unit_scale=True, desc=self.desc)
        downloaded = block_num * block_size
        self.pbar.update(min(downloaded, total_size) - self.pbar.n)
        if downloaded >= total_size:
            self.pbar.close()


def download_file(url: str, out_path: Path, force: bool = False) -> None:
    if out_path.exists() and not force:
        print(f"[skip] 已存在：{out_path}")
        return
    print(f"[download] {url}")
    urllib.request.urlretrieve(url, out_path, _Progress(out_path.name))


def extract_tar(tar_path: Path, root: Path) -> None:
    print(f"[extract] {tar_path} -> {root}")
    with tarfile.open(tar_path) as tar:
        tar.extractall(root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/raw", help="原始数据保存目录")
    parser.add_argument("--force", action="store_true", help="强制重新下载")
    args = parser.parse_args()

    root = ensure_dir(args.root)
    for name, url in URLS.items():
        tar_path = root / Path(url).name
        download_file(url, tar_path, args.force)
        extract_tar(tar_path, root)

    voc_dir = root / "VOCdevkit" / "VOC2007"
    print(f"[done] VOC2007 目录：{voc_dir}")


if __name__ == "__main__":
    main()
