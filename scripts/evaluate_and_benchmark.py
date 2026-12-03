#!/usr/bin/env python3
"""Evaluate one checkpoint and measure FP32 batch-1 pure-forward latency."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def measure_forward(model, imgsz: int, device: str, warmup: int, repeat: int):
    import torch
    dev = torch.device(f"cuda:{device}" if device not in ("cpu", "") else "cpu")
    net = model.to(dev).eval().float()
    x = torch.zeros(1, 3, imgsz, imgsz, device=dev)
    with torch.no_grad():
        for _ in range(warmup):
            net(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeat):
            net(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / repeat
    return ms, 1000.0 / ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Native or PRA-YOLO source directory")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val", choices=("train", "val", "test"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--repeat", type=int, default=200)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo).resolve()))
    from ultralytics import YOLO
    model = YOLO(str(Path(args.weights).resolve()))
    result = model.val(
        data=str(Path(args.data).resolve()), split=args.split, imgsz=args.imgsz,
        batch=args.batch, device=args.device, conf=args.conf, iou=args.iou,
        plots=False, verbose=False, half=False,
    )
    ms, fps = measure_forward(model.model, args.imgsz, args.device, args.warmup, args.repeat)
    box = result.box
    payload = {
        "weights": str(Path(args.weights).resolve()), "split": args.split,
        "imgsz": args.imgsz, "batch": args.batch, "conf": args.conf, "iou": args.iou,
        "precision": float(box.mp), "recall": float(box.mr),
        "map50": float(box.map50), "map50_95": float(box.map),
        "parameters": sum(p.numel() for p in model.model.parameters()),
        "forward_latency_ms_fp32_batch1": ms, "forward_fps_fp32_batch1": fps,
        "warmup": args.warmup, "repeat": args.repeat,
        "note": "Pure model forward only; preprocessing, NMS, I/O, and plotting excluded."
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
