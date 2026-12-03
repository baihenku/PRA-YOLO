# 复现材料状态说明

以下清点针对原始研究归档。公开源码目录保留源码、划分和指标 JSON；训练日志和 checkpoint 二进制保存在原归档。

## 已补齐并核验

1. `apply_wiou_patch.py`：最终 B2 参数为 `alpha=1.30`、`delta=4.75`、EMA momentum `0.01`。
2. AR-BiFPN R3 完整仓库、模型 YAML、确定性初始化脚本和固定源码提交信息。
3. HRIPCB/PCB-DET-YOLO 的 `split_manifest.csv`，计数为 train/val/test = 555/69/69。
4. Linux 训练环境记录：Python 3.12.4、PyTorch 2.6.0+cu124、TorchVision 0.21.0+cu124、CUDA 12.4、RTX 4090 23 GB。
5. 已归档的原生 YOLOv12n 与 PRA-YOLO seed42 checkpoint、`args.yaml`、`results.csv` 和训练日志。
6. 基线、B1、PRA-YOLO 的三种子验证 JSON，以及独立 test69 JSON。
7. 可移植的训练、验证和纯前向测速入口。

## 必须区分的结果口径

论文主表记录的单次代表性结果为：

- YOLOv12n：mAP@0.5 = 95.73%，mAP@0.5:0.95 = 51.50%。
- PRA-YOLO B2：mAP@0.5 = 97.10%，mAP@0.5:0.95 = 52.44%。

现存归档中没有找到能同时复评出上述两组数字的对应 checkpoint/原始评估 JSON。归档中的后续三种子复核是另一组实验：PRA-YOLO seed44 的 mAP@0.5:0.95 为 52.44%，但 mAP@0.5 为 96.58%，不能冒充论文主表的 `97.10/52.44` 单次结果。

因此本包采取以下处理：

- 保留论文主表数值作为 `paper_reported_metrics.json` 中的“reported-only”记录；
- 将已找回的 checkpoint、args、日志和多种子 JSON 原样保存，并标注真实 SHA-256；
- 不声称归档 checkpoint 与论文主表单次结果一一对应；
- 建议公开版本将三种子均值/标准差作为主要可复核结果，或重新运行固定 seed42 后更新论文主表与 checkpoint。

这不是代码缺失：B2 训练代码、数据划分和环境均已恢复。缺失的是论文主表那次单独运行对应的原始权重与评估文件。
