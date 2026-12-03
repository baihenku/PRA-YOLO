# PRA-YOLO B2

PRA-YOLO adds an adaptive residual BiFPN to the YOLOv12n neck and reweights bounding-box regression with QBDR. B2 uses alpha 1.30, delta 4.75 and EMA momentum 0.01.

## Setup

1. Use Python 3.12. Install PyTorch 2.6.0 and TorchVision 0.21.0 for your platform, then install the dependencies in `requirements.txt`.
2. Obtain HRIPCB from the [Peking University dataset page](https://robotics.pkusz.edu.cn/resources/datasetENG/). Prepare YOLO-format images and labels according to `splits/split_manifest.csv` and the six class indices in the data template. The fixed split has 555 training, 69 validation and 69 test images.
3. Copy `configs/data_r678_pcb.template.yaml` to `configs/data_r678_pcb.yaml` and set its `path` to the absolute dataset root. Check both the package and local dataset with:

   ```sh
   python scripts/verify_package.py --data-root /absolute/path/to/PCB-DET-YOLO
   ```

4. Obtain the original YOLOv12n COCO checkpoint from the [upstream project](https://github.com/sunsmarterjie/yolov12) and save it as `weights/yolov12n.pt`. The checkpoint used in this study has SHA-256 `419ff3dca37d69bacc93a50fa0c186a1c6f9fe62fae0f108b0872829689e9ca6`.

## Train and evaluate HRIPCB

```sh
python scripts/train_b2.py --data configs/data_r678_pcb.yaml --device 0
python scripts/train_baseline.py --data configs/data_r678_pcb.yaml --device 0
python scripts/evaluate_and_benchmark.py \
  --repo source/pra_yolo_b2 --weights /absolute/path/to/best.pt \
  --data configs/data_r678_pcb.yaml --split val --device cpu \
  --output outputs/pra_seed42_val.json
```

Use `source/yolov12_original` with the trained baseline checkpoint. Use `--split test` for the held-out HRIPCB split. The benchmark reports forward-only timing for the selected device. The reference hardware and software versions are recorded in `environment_record.json`.

## Results and provenance

`metrics/` contains archived per-seed HRIPCB and DsPCBSD+ results with machine-specific paths removed. `AUDIT.md` summarizes the offline checks. DsPCBSD+ results are included as archived metrics; the provided training entry points are for HRIPCB.

`paper_reported_metrics.json` records the earlier single-run manuscript values. The matching raw evaluation files and checkpoints for those values were not located in the available archive. Dataset images, annotations and checkpoint binaries are kept outside this source release.

The vendored YOLOv12 source is based on commit `64d5ffc6db35a1bde446689ab8450ecd43475e00`. See `configs/PROVENANCE.json` and the license files in both source trees. This source distribution uses AGPL-3.0.
