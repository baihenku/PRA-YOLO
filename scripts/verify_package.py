#!/usr/bin/env python3
"""Verify source markers, split counts, optional dataset files, and reference hashes."""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path)
    args = ap.parse_args()
    loss = ROOT / "source" / "pra_yolo_b2" / "ultralytics" / "utils" / "loss.py"
    text = loss.read_text(encoding="utf-8")
    for marker in ("QBDR_ALPHA = 1.3", "QBDR_DELTA = 4.75", "QBDR_EMA_MOMENTUM = 0.01"):
        assert marker in text, f"missing loss marker: {marker}"

    manifest = ROOT / "splits" / "split_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    counts = Counter(r["split"] for r in rows)
    assert counts == {"train": 555, "val": 69, "test": 69}, counts

    missing = []
    if args.data_root:
        for row in rows:
            for key in ("output_image", "output_label"):
                p = args.data_root / row[key]
                if not p.exists():
                    missing.append(str(p))
        assert not missing, f"missing dataset files: {len(missing)} (first: {missing[:3]})"

    print("B2 patch: OK")
    print("split counts:", dict(counts))
    for rel in (
        "weights/yolov12n.pt",
        "reference_runs/pra_seed42/best.pt",
        "reference_runs/baseline_seed42/best.pt",
    ):
        p = ROOT / rel
        if p.exists():
            print(rel, sha256(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
