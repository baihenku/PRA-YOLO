#!/usr/bin/env python3
"""Train the native YOLOv12n baseline using the paper protocol."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--project", default=str(ROOT / "runs" / "baseline"))
    ap.add_argument("--name", default="pcb200_seed42")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    repo = (ROOT / "source" / "yolov12_original").resolve()
    sys.path.insert(0, str(repo))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".runtime" / "ultralytics"))
    from ultralytics import YOLO

    model = YOLO(str(ROOT / "configs" / "yolov12n-baseline-reference.yaml"))
    model.load(str(ROOT / "weights" / "yolov12n.pt"))
    model.train(
        data=str(Path(args.data).resolve()), epochs=2 if args.smoke else args.epochs,
        batch=args.batch, imgsz=640, device=args.device, workers=args.workers,
        project=str(Path(args.project).resolve()), name=args.name, exist_ok=False,
        seed=args.seed, deterministic=True, patience=0, optimizer="AdamW",
        lr0=0.001, lrf=0.01, momentum=0.9, weight_decay=0.0005,
        warmup_epochs=3.0, cos_lr=False, close_mosaic=10, amp=True, plots=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
