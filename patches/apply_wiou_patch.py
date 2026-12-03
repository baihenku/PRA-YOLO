# -*- coding: utf-8 -*-
"""Apply the PRA-YOLO B2 QBDR/WIoU-v3 parameterization to YOLOv12.

The patch changes only ``BboxLoss.forward``.  DFL and classification losses
remain unchanged.  The implemented box term is

    L_iou = 1 - CIoU
    beta  = stopgrad(L_iou) / EMA(L_iou)
    r     = beta / (delta * alpha ** (beta - delta))
    L_box = sum(r * L_iou * weight) / target_scores_sum

For B2, alpha=1.30, delta=4.75, and EMA momentum=0.01.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


CONST_BEGIN = "# === QBDR_B2_CONST_BEGIN ==="
CONST_END = "# === QBDR_B2_CONST_END ==="
PATCH_BEGIN = "        # === QBDR_B2_PATCH_BEGIN ==="
PATCH_END = "        # === QBDR_B2_PATCH_END ==="


def patch(repo: Path, alpha: float, delta: float, momentum: float = 0.01) -> None:
    loss_path = repo / "ultralytics" / "utils" / "loss.py"
    if not loss_path.is_file():
        raise FileNotFoundError(f"loss.py not found: {loss_path}")

    source = loss_path.read_text(encoding="utf-8")
    if PATCH_BEGIN in source:
        raise RuntimeError("QBDR B2 patch is already present; start from an unpatched repository")

    constants = (
        f"{CONST_BEGIN}\n"
        f"QBDR_ALPHA = {alpha!r}\n"
        f"QBDR_DELTA = {delta!r}\n"
        f"QBDR_EMA_MOMENTUM = {momentum!r}\n"
        f"{CONST_END}\n"
    )

    # Insert constants after the final top-level import in the import block.
    lines = source.splitlines(keepends=True)
    last_import = max(
        i for i, line in enumerate(lines[:160]) if line.startswith("import ") or line.startswith("from ")
    )
    lines.insert(last_import + 1, constants)
    source = "".join(lines)

    original = (
        "        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)\n"
        "        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum"
    )
    replacement = (
        "        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)\n"
        f"{PATCH_BEGIN}\n"
        "        iou_loss = 1.0 - iou\n"
        "        with torch.no_grad():\n"
        "            batch_mean = iou_loss.detach().mean()\n"
        "            if not hasattr(self, \"_qbdr_ema\"):\n"
        "                self._qbdr_ema = batch_mean.clone()\n"
        "            else:\n"
        "                self._qbdr_ema = (\n"
        "                    (1.0 - QBDR_EMA_MOMENTUM) * self._qbdr_ema.to(iou.device)\n"
        "                    + QBDR_EMA_MOMENTUM * batch_mean\n"
        "                )\n"
        "            beta = iou_loss.detach() / self._qbdr_ema.clamp_min(1e-7)\n"
        "            focus = beta / (QBDR_DELTA * torch.pow(QBDR_ALPHA, beta - QBDR_DELTA))\n"
        "        loss_iou = (focus * iou_loss * weight).sum() / target_scores_sum\n"
        f"{PATCH_END}"
    )
    count = source.count(original)
    if count != 1:
        raise RuntimeError(f"Expected one BboxLoss CIoU block, found {count}; source layout changed")
    source = source.replace(original, replacement, 1)

    # Guard against accidental changes to the rotated-box loss with a structural check.
    if len(re.findall(r"class RotatedBboxLoss", source)) != 1:
        raise RuntimeError("Unexpected RotatedBboxLoss structure")

    loss_path.write_text(source, encoding="utf-8", newline="\n")
    print(f"[ok] QBDR B2 patch applied: alpha={alpha}, delta={delta}, momentum={momentum}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--alpha", type=float, default=1.30)
    parser.add_argument("--delta", type=float, default=4.75)
    parser.add_argument("--momentum", type=float, default=0.01)
    args = parser.parse_args()
    patch(args.repo, args.alpha, args.delta, args.momentum)


if __name__ == "__main__":
    main()
