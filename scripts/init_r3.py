#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R3 的确定性初始化：复现"与原版同 COCO 起点、同 seed、同原生加载规则"的起点。

流程（与原实验 candidate_experiment.py 完全一致）：
  1. 用官方 yolov12n.pt 载入一份"参考模型"（基线 YAML，nc=6）；
  2. 用 seed=42 构建 R3 模型；
  3. 把参考模型的 0..20 层（骨干+原颈部）与最后的 Detect 逐张量拷进 R3 模型；
  4. 恢复构建前保存的 CPU RNG 状态，使新增分支的随机初始化与原版初始化序列一致。

目的：保证 R3 与原版/其他候选**唯一的差别是结构**，不是初始化运气。

注意：本模块必须在 import ultralytics 之前把 repo 目录插到 sys.path 最前，
      因此提供 prepare_path() 供 train_one.py / verify_bundle.py 调用。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent.parent
DEFAULT_REPO = BUNDLE / "repo"
DEFAULT_WEIGHTS = BUNDLE / "weights/yolov12n.pt"
DEFAULT_BASELINE_YAML = BUNDLE / "configs/yolov12n-baseline-reference.yaml"
DEFAULT_CFG = BUNDLE / "repo/ultralytics/cfg/models/v12/yolov12n-bifpn-r3-staged.yaml"

# 参考模型里要保持一致的层索引（0..20 共 21 层 + 最后 1 层 Detect）
TRANSFER_LAYERS = list(range(21)) + [-1]


def prepare_path(repo: Path = DEFAULT_REPO):
    """把本地 ultralytics 源码放到导入路径最前，避免误用 pip 装的版本。"""
    repo = Path(repo).resolve()
    sys.path.insert(0, str(repo))
    import os
    # 让 ultralytics 的配置/字体缓存写进包内目录，避免污染用户主目录或联网下载字体
    cfg_dir = BUNDLE / ".runtime/ultralytics_config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg_dir))
    return repo


def build_reference(nc: int, weights: Path, baseline_yaml: Path, seed: int = 42):
    """构建与原版同起点的参考模型。"""
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import init_seeds

    source = YOLO(str(weights)).model.float()
    init_seeds(seed, deterministic=True)
    reference = DetectionModel(str(baseline_yaml), nc=nc, verbose=False)
    reference.load(source)
    rng = torch.get_rng_state()
    return reference, rng


def build_r3_model(cfg: Path = DEFAULT_CFG, nc: int = 6, seed: int = 42,
                   weights: Path = DEFAULT_WEIGHTS,
                   baseline_yaml: Path = DEFAULT_BASELINE_YAML,
                   with_reference: bool = False):
    """按原实验口径构建 R3 模型（含逐张量断言）。"""
    import torch
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import init_seeds

    reference, rng = build_reference(nc, Path(weights), Path(baseline_yaml), seed)

    init_seeds(seed, deterministic=True)
    model = DetectionModel(str(cfg), nc=nc, verbose=False)

    for i in TRANSFER_LAYERS:
        ref_sd = reference.model[i].state_dict()
        model.model[i].load_state_dict(ref_sd, strict=True)
        got = model.model[i].state_dict()
        assert all(torch.equal(got[k], ref_sd[k]) for k in ref_sd), f"layer {i} 初始化不一致"

    torch.set_rng_state(rng)

    report = {
        "seed": seed,
        "nc": nc,
        "cfg": str(cfg),
        "baseline_yaml": str(baseline_yaml),
        "weights": str(weights),
        "transferred_layers": TRANSFER_LAYERS,
        "parameters": sum(p.numel() for p in model.parameters()),
        "note": "原 0-20 层与 Detect 逐张量等于同 seed 原版；新增分支随机初始化；CPU RNG 已恢复",
    }
    return (model, reference, report) if with_reference else (model, report)


def assert_param_count(report: dict, expected: int | None = None):
    """默认 R3（channels=128, bottleneck=16）应有 2,775,911 参数。"""
    got = report["parameters"]
    if expected is not None and got != expected:
        raise AssertionError(f"参数量 {got} != 期望 {expected}")
    return got


if __name__ == "__main__":
    prepare_path()
    _, rep = build_r3_model()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print("参数量:", rep["parameters"], "(基线口径 2,775,911)")
