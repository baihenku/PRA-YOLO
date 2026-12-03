#!/usr/bin/env python3
"""Train PRA-YOLO B2 with deterministic R3 initialization."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import init_r3  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--project", default=str(ROOT / "runs" / "pra_yolo_b2"))
    ap.add_argument("--name", default="pcb200_seed42")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    repo = ROOT / "source" / "pra_yolo_b2"
    cfg = ROOT / "configs" / "yolov12n-bifpn-r3-staged.yaml"
    base_yaml = ROOT / "configs" / "yolov12n-baseline-reference.yaml"
    weights = ROOT / "weights" / "yolov12n.pt"
    init_r3.prepare_path(repo)

    import yaml
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    model, report = init_r3.build_r3_model(
        cfg=cfg, nc=6, seed=args.seed, weights=weights, baseline_yaml=base_yaml
    )
    assert report["parameters"] == 2775911, report

    recipe_path = ROOT / "configs" / "reference_recipe_pcb.yaml"
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8")) or {}
    for key in ("save_dir", "resume", "task", "mode", "model", "data", "project", "name"):
        recipe.pop(key, None)
    recipe.update({
        "model": str(cfg), "data": str(Path(args.data).resolve()),
        "project": str(Path(args.project).resolve()), "name": args.name,
        "epochs": 2 if args.smoke else args.epochs, "batch": args.batch,
        "imgsz": 640, "device": args.device, "workers": args.workers,
        "seed": args.seed, "deterministic": True, "exist_ok": False,
        "patience": 0, "optimizer": "AdamW", "lr0": 0.001, "lrf": 0.01,
        "momentum": 0.9, "weight_decay": 0.0005, "warmup_epochs": 3.0,
        "cos_lr": False, "close_mosaic": 10, "amp": True, "plots": True,
    })

    class InjectedTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if self.args.resume:
                raise ValueError("Implicit resume is disabled for reproducibility")
            self.save_dir.mkdir(parents=True, exist_ok=True)
            (self.save_dir / "initialization.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return model

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    trainer = InjectedTrainer(overrides=recipe)
    trainer.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
