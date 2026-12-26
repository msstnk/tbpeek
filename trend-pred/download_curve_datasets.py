#!/usr/bin/env python3
"""Download the open learning-curve datasets into data/curve_datasets/.

Sources (see curve_datasets.md for details and licences):
  hudson      Hugging Face dataset ASASLab/hudson-esplanade-tensorboard
              (native tfevents, 47 runs)
  pd1         Google Research PD1 tarball (JSONL trial results)
  lcbench     LCBench data_2k_lw.zip from figshare (article 11662422)
  nasbench201 NAS-Bench-201 v1.0 benchmark .pth via a Google
              Drive mirror (sha256 pinned in convert_curve_datasets.py)
  taskset     TaskSet npz files from the public GCS bucket
              gs://task_set_data/task_set_data/ (bounded subset)

Usage: .venv/bin/python download_curve_datasets.py [source ...]
With no arguments all sources are downloaded. Existing complete
files are skipped; partial big files are resumed with curl -C -.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data" / "curve_datasets"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def curl(url: str, dest: Path, min_size: int = 0) -> None:
    if dest.exists() and dest.stat().st_size >= max(min_size, 1) and min_size:
        log(f"skip (exists, {dest.stat().st_size} bytes): {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"download {url} -> {dest}")
    subprocess.run(
        ["curl", "-L", "--retry", "3", "-C", "-", "-o", str(dest), url],
        check=True,
    )
    log(f"done {dest.name}: {dest.stat().st_size} bytes")


def fetch_json(url: str):
    with urllib.request.urlopen(url) as r:
        return json.load(r)


def hudson() -> None:
    out = ROOT / "hudson"
    api = (
        "https://huggingface.co/api/datasets/"
        "ASASLab/hudson-esplanade-tensorboard/tree/main?recursive=true"
    )
    entries = fetch_json(api)
    files = [e["path"] for e in entries if e["type"] == "file"]
    log(f"hudson: {len(files)} files listed")
    total = 0
    for i, path in enumerate(files, 1):
        dest = out / path
        if dest.exists():
            total += dest.stat().st_size
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = (
            "https://huggingface.co/datasets/"
            "ASASLab/hudson-esplanade-tensorboard/resolve/main/" + path
        )
        urllib.request.urlretrieve(url, dest)
        total += dest.stat().st_size
        if i % 20 == 0 or i == len(files):
            log(f"hudson: {i}/{len(files)} files, {total / 1e6:.1f} MB")
    log(f"hudson complete: {total} bytes")


def pd1() -> None:
    raw = ROOT / "pd1" / "raw"
    tar_path = raw / "pd1.tar.gz"
    curl(
        "https://storage.googleapis.com/gresearch/pint/pd1.tar.gz",
        tar_path,
        min_size=240_000_000,
    )
    dest = ROOT / "pd1"
    marker = dest / ".extracted"
    if not marker.exists():
        log("pd1: extracting")
        with tarfile.open(tar_path) as tf:
            tf.extractall(dest)
        marker.touch()
    log("pd1 complete")


def lcbench() -> None:
    raw = ROOT / "lcbench" / "raw"
    art = fetch_json("https://api.figshare.com/v2/articles/11662422")
    target = next(f for f in art["files"] if f["name"] == "data_2k_lw.zip")
    zip_path = raw / "data_2k_lw.zip"
    curl(target["download_url"], zip_path, min_size=300_000_000)
    dest = ROOT / "lcbench"
    marker = dest / ".extracted"
    if not marker.exists():
        log("lcbench: extracting")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest)
        marker.touch()
    log("lcbench complete")


def nasbench201() -> None:
    raw = ROOT / "nasbench201" / "raw"
    curl(
        # Google Drive mirror (confirm=t skips the large-file virus-scan page)
        "https://drive.usercontent.google.com/download"
        "?id=1SKW0Cu0u8-gb18zDpaAGi0f74UdXeGKs&export=download&confirm=t",
        raw / "NAS-Bench-201-v1_0-e61699.pth",
        min_size=2_000_000_000,
    )
    log("nasbench201 complete")


def taskset(max_bytes: int = 1_500_000_000) -> None:
    out = ROOT / "taskset" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    items = []
    page_token = ""
    while True:
        url = (
            "https://storage.googleapis.com/storage/v1/b/task_set_data/o"
            "?prefix=task_set_data/&fields=items(name,size),nextPageToken"
        )
        if page_token:
            url += f"&pageToken={page_token}"
        resp = fetch_json(url)
        items.extend(resp.get("items", []))
        page_token = resp.get("nextPageToken", "")
        if not page_token:
            break
    npz = [i for i in items if i["name"].endswith(".npz")]
    total_all = sum(int(i["size"]) for i in npz)
    log(f"taskset: {len(npz)} npz files in bucket, {total_all / 1e9:.1f} GB total")
    got = 0
    for i in npz:
        if got >= max_bytes:
            break
        dest = out / Path(i["name"]).name
        size = int(i["size"])
        if dest.exists() and dest.stat().st_size == size:
            got += size
            continue
        url = "https://storage.googleapis.com/task_set_data/" + i["name"]
        curl(url, dest, min_size=size)
        got += size
        log(f"taskset: cumulative {got / 1e9:.2f} GB")
    log(f"taskset subset complete: {got} bytes")


def main() -> None:
    import urllib.parse  # noqa: F401  (used by taskset)

    sources = {
        "hudson": hudson,
        "pd1": pd1,
        "lcbench": lcbench,
        "nasbench201": nasbench201,
        "taskset": taskset,
    }
    wanted = sys.argv[1:] or list(sources)
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        log(f"=== {name} ===")
        try:
            sources[name]()
        except Exception as e:  # keep going with the other sources
            log(f"ERROR in {name}: {type(e).__name__}: {e}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
