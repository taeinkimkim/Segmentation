# EfficientDet-Based Pedestrian Surface Segmentation for Assistive AI Glasses

Code, configurations, data splits and evaluation scripts for the paper

> **An Empirical Study of Capacity Allocation for EfficientDet-Based Pedestrian Surface Segmentation on Assistive AI Glasses**
> *Electronics* (MDPI), 2026.

The repository covers everything needed to reproduce the reported results except the images themselves, which cannot be redistributed (see [Datasets](#datasets)).

| Item | Where |
|---|---|
| Selected stopping epoch for each run | [Stopping epochs](#stopping-epochs) |
| Exact architecture configuration of each run | `config.json` of each run in [Checkpoints](#checkpoints) (used directly by `train.py --config`) |
| Model definitions | [`models/efficientdet_seg.py`](models/efficientdet_seg.py), [`models/`](models) (baselines), [`seg/model.py`](seg/model.py); details in [Models](#models) |
| Split manifests | [`manifests/split_frame_seed42.json`](manifests/split_frame_seed42.json) (ID), [`manifests/barrierfree_ood_eval_images.csv`](manifests/barrierfree_ood_eval_images.csv) (OOD) |
| Preprocessing code | [`seg/data.py`](seg/data.py) (`SegTransform`), [`seg/labels.py`](seg/labels.py) (label mapping) |
| Evaluation code | [`seg/metrics.py`](seg/metrics.py), [`evaluate.py`](evaluate.py), [`evaluate_ood.py`](evaluate_ood.py), [`grouped_bootstrap.py`](grouped_bootstrap.py) |
| Trained weights | [Checkpoints](#checkpoints) (Google Drive) |
| Dataset access conditions | [Datasets](#datasets) |

## Environment

- Python 3.12, PyTorch 2.14.1 + CUDA 13.2, single NVIDIA GPU (training and evaluation).
- `pip install -r requirements.txt` (install the CUDA build of PyTorch first, as noted in the file).
- Jetson Orin Nano deployment: [`jetson_experiments/`](jetson_experiments) and `jetson_experiments/requirements-jetson.txt`.

## Datasets

Both datasets are distributed by AI Hub (Republic of Korea). They are free to use, but **only Korean nationals can download them, after signing up for AI Hub and applying for the dataset**. We therefore release only file lists and label mappings, not images.

| Role | AI Hub dataset |
|---|---|
| In-distribution (ID): training, validation, test | [인도보행 영상 (Pedestrian sidewalk video)](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=189), surface masking subset |
| Out-of-distribution (OOD): evaluation only | [베리어프리존(장애물 없는 생활공간) 주행영상 (Barrier-free zone driving video)](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=186) |

Expected directory layout after unzipping:

```
<ID_ROOT>/                    # 서피스마스킹
  Surface_1/Surface_001/*.jpg
  Surface_1/Surface_001/MASK/*.png
  ...
<OOD_ROOT>/                   # 베리어프리존(장애물 없는 생활공간) 주행영상
  Training/[원천]<region>_.../*.jpg      Training/[라벨]<region>_.../*.json
  Validation/[원천]<region>_.../*.jpg    Validation/[라벨]<region>_.../*.json
```

### ID: label mapping and split

- The 22 original surface labels are merged into 8 classes (Background, Sidewalk, Braille Block, Roadway, Crosswalk, Alley, Bike Lane, Caution Zone); see `MERGED_CLASSES` in [`seg/labels.py`](seg/labels.py).
- Split: [`manifests/split_frame_seed42.json`](manifests/split_frame_seed42.json), made with `python make_manifest.py --data-root <ID_ROOT>`. It is a **random frame-level split** (seed 42, 80/10/10): 37,082 / 4,635 / 4,635 images.
- The dataset provides no video, location or session identifiers. The `Surface_XXX` folders are annotation batches, and consecutive frames inside a folder show different places, so neither a video-level nor a folder-level split can be constructed from the released data.
- Instead, we quantify scene overlap between splits with DINOv2 image embeddings ([`scene_groups.py`](scene_groups.py)). Test frames with a near-duplicate (cosine ≥ 0.94) are 6.8% for training and 1.7% for validation. We report scene-grouped bootstrap intervals and scene-disjoint subsets ([`grouped_bootstrap.py`](grouped_bootstrap.py)).
- The manifest stores relative paths. Pass `--data-root <ID_ROOT>` to the scripts; the absolute `data_root` recorded in the manifest refers to our machine.

### OOD: label mapping and cleaning

- The barrier-free polygon labels are mapped to 6 classes (Background, Sidewalk/Roadway/Alley, Braille Block, Crosswalk, Bike Lane, Caution Zone); see `OOD_CLASSES`, `FALLBACKS` and `OOD_DRAW_ORDER` in [`seg/barrierfree.py`](seg/barrierfree.py).
  - Sidewalk, Roadway and Alley are merged because the barrier-free labels describe surface material rather than surface type.
  - Model predictions are merged in the same way.
- Images are removed in two steps:
  1. Rule-based removal ([`clean_barrierfree.py`](clean_barrierfree.py), [`seg/barrierfree_filter.py`](seg/barrierfree_filter.py)).
  2. Removal of images whose visible road surface is largely unlabeled ([`find_unlabeled_surface.py`](find_unlabeled_surface.py)). Road and sidewalk area is estimated with SegFormer-B0 (Cityscapes), and an image is removed when its unlabeled surface exceeds 10% of the image.
     - The per-image ratios are in `manifests/barrierfree_surface_{Training,Validation}.csv`. The script reuses them, so SegFormer does not need to be rerun.
- Result: 33,720 images from 1,252 recording sessions (session = region + recording device + date). The exact list is in [`manifests/barrierfree_ood_eval_images.csv`](manifests/barrierfree_ood_eval_images.csv).

```bash
python clean_barrierfree.py --root "<OOD_ROOT>/Training" --apply
python clean_barrierfree.py --root "<OOD_ROOT>/Validation" --apply
python find_unlabeled_surface.py --data-root "<OOD_ROOT>" --threshold 0.10 --apply
```

Both scripts move files to `<root>_removed` folders (reversible) and write the moved lists to `manifests/`.

## Preprocessing

[`seg/data.py`](seg/data.py), `SegTransform`:

- **Resize:** each 1920 × 1080 image is resized directly to 512 × 512, with no cropping and no aspect-ratio preservation. Images use bilinear interpolation; label masks use nearest-neighbour.
- **Training-only augmentation:** random horizontal flip (p = 0.5) and color jitter (brightness, contrast and saturation 0.2; hue 0.02).
- **Normalization:** ImageNet mean and standard deviation.
- Evaluation uses the same resize and no augmentation. All metrics are computed at 512 × 512.

## Models

All models map a `(B, 3, 512, 512)` image to `(B, 8, 512, 512)` logits ([`seg/model.py`](seg/model.py)).

### EfficientDet-Seg ([`models/efficientdet_seg.py`](models/efficientdet_seg.py))

A configuration is written `W_bifpn/D_bifpn/W_class/D_class`; the final model is 96/3/32/1.

- **Backbone:** torchvision EfficientNet-B0, initialized with ImageNet weights (`IMAGENET1K_V1`). Pyramid inputs are the outputs of the first `features` block that reaches each stride:

  | Level | `features` index | Channels | Stride |
  |---|---|---|---|
  | P2 | 2 | 24 | 4 |
  | P3 | 3 | 40 | 8 |
  | P4 | 4 | 80 | 16 |
  | P5 | 6 | 192 | 32 |

  `features[7]` and `features[8]` are executed in PyTorch but unused. They are excluded from the active parameter count and FLOPs ([`model_complexity.py`](model_complexity.py)) and are absent from the exported ONNX / TensorRT graph.
- **Projection:** a 1 × 1 Conv + BN + SiLU maps P2–P5 to `W_bifpn` channels. P6 and P7 come from successive stride-2 depthwise-separable 3 × 3 convolutions on the projected P5.
- **BiFPN:** `D_bifpn` repeated layers over P2–P7.
  - Top-down path: new nodes at P6 → P2, starting from the P7 input (P2_out is the top-down P2 node).
  - Bottom-up path: new nodes at P3 → P7, starting from P2_out.
  - Because the head uses only P2, the bottom-up nodes of the last BiFPN layer do not affect the output and are excluded from the active parameter and FLOP counts.
  - Fusion: EfficientDet fast normalized fusion, `O = Σ ReLU(w_i)·I_i / (ε + Σ ReLU(w_j))`, ε = 1e-4. Two inputs on the top-down path; three on the bottom-up path, two at P7.
  - Each fused node is followed by a depthwise-separable 3 × 3 conv (depthwise Conv + BN + SiLU, then pointwise Conv + BN + SiLU).
  - Upsampling: nearest-neighbour interpolation. Downsampling: 2 × 2 max pooling.
- **Segmentation head:** uses only the P2 output of the last BiFPN layer.
  - A 1 × 1 Conv + BN + SiLU projects to `W_class` channels.
  - Then `D_class` depthwise-separable 3 × 3 blocks, a 1 × 1 classifier, and bilinear upsampling (`align_corners=False`) to the input size.
- **Batch normalization:**
  - Projection, BiFPN and head: `eps = 1e-3`, `momentum = 0.01`.
  - Backbone: torchvision defaults (`eps = 1e-5`, `momentum = 0.1`).
  - No layer is frozen. BN statistics are updated in training mode and running statistics are used in evaluation (`model.eval()`).

### Baselines ([`models/`](models))

Adapted from public implementations (sources are given at the top of each file):

- **Fast-SCNN:** from Tramac/Fast-SCNN-pytorch, trained from scratch.
- **BiSeNetV1:** from CoinCheung/BiSeNet. ResNet-18 ImageNet weights from torchvision.
- **PIDNet-S:** from XuJiacong/PIDNet.
  - ImageNet weights `PIDNet_S_ImageNet.pth.tar` come from the official repository and go in `pretrained_models/`.
  - The auxiliary P/D heads are removed and the output is upsampled to the input size.

All baselines return a single logit map and are trained with the same loss and schedule as EfficientDet-Seg.

## Training

[`train.py`](train.py), [`seg/engine.py`](seg/engine.py):

- **Loss and optimizer:** pixel-wise cross-entropy; AdamW (lr 1e-4, weight decay 1e-4).
- **Schedule:** OneCycle schedule (5% warm-up, cosine decay); batch size 4; mixed precision (AMP).
- **Seeds:** 17, 42 and 73.
- **Early stopping:** up to 50 epochs. Validation mIoU is evaluated after every epoch and `best.pt` keeps the epoch with the highest value. Training stops after 3 epochs without improvement.

Each run is fully described by the `config.json` in its checkpoint folder ([Checkpoints](#checkpoints)):

```bash
python train.py --config checkpoints/effdet_seg_96_3_32_1_seed_17/config.json --data-root "<ID_ROOT>"
python train.py --config checkpoints/pidnet_s_seed_17/config.json --data-root "<ID_ROOT>"
```

Any other option given after `--config` overrides the file (`python train.py --help`). [`run_ablation.py`](run_ablation.py) runs whole sweeps; for example, `python run_ablation.py --patience 3 --suffix patience3` runs the EfficientDet-Seg ablation and `--mode baselines` runs the baselines. In the baseline configs, the `W_*` / `D_*` fields are ignored.

## Stopping epochs

Entries are **best epoch / last epoch (best validation mIoU)**. The best epoch is the checkpoint used for all reported results. The last epoch is where early stopping ended training, 3 epochs after the best one.

| Model (W_bifpn/D_bifpn/W_class/D_class) | Seed 17 | Seed 42 | Seed 73 |
|---|---|---|---|
| Fast-SCNN | 9 / 12 (0.6428) | 17 / 20 (0.6841) | 8 / 11 (0.6440) |
| BiSeNetV1 | 7 / 10 (0.7147) | 14 / 17 (0.7332) | 7 / 10 (0.7144) |
| PIDNet-S | 9 / 12 (0.7393) | 15 / 18 (0.7475) | 20 / 23 (0.7482) |
| EfficientDet-Seg 64/1/64/3 | 11 / 14 (0.7506) | 3 / 6 (0.7025) | 5 / 8 (0.7331) |
| EfficientDet-Seg 64/2/64/3 | 7 / 10 (0.7459) | 5 / 8 (0.7292) | 10 / 13 (0.7526) |
| EfficientDet-Seg 64/3/32/3 | 13 / 16 (0.7476) | 9 / 12 (0.7429) | 11 / 14 (0.7480) |
| EfficientDet-Seg 64/3/64/1 | 8 / 11 (0.7451) | 13 / 16 (0.7489) | 11 / 14 (0.7573) |
| EfficientDet-Seg 64/3/64/2 | 8 / 11 (0.7333) | 6 / 9 (0.7280) | 8 / 11 (0.7412) |
| EfficientDet-Seg 64/3/64/3 | 10 / 13 (0.7462) | 5 / 8 (0.7102) | 6 / 9 (0.7310) |
| EfficientDet-Seg 64/3/64/4 | 7 / 10 (0.7337) | 9 / 12 (0.7436) | 8 / 11 (0.7353) |
| EfficientDet-Seg 64/3/96/3 | 7 / 10 (0.7369) | 8 / 11 (0.7421) | 11 / 14 (0.7445) |
| EfficientDet-Seg 64/3/128/3 | 10 / 13 (0.7399) | 6 / 9 (0.7319) | 7 / 10 (0.7403) |
| EfficientDet-Seg 64/4/64/3 | 11 / 14 (0.7403) | 12 / 15 (0.7467) | 5 / 8 (0.7222) |
| EfficientDet-Seg 64/5/64/3 | 14 / 17 (0.7471) | 15 / 18 (0.7457) | 11 / 14 (0.7148) |
| EfficientDet-Seg 96/1/64/3 | 4 / 7 (0.7284) | 6 / 9 (0.7375) | 12 / 15 (0.7488) |
| EfficientDet-Seg 96/2/64/3 | 12 / 15 (0.7406) | 12 / 15 (0.7558) | 13 / 16 (0.7581) |
| EfficientDet-Seg 96/3/32/1 | 13 / 16 (0.7630) | 9 / 12 (0.7460) | 9 / 12 (0.7574) |
| EfficientDet-Seg 96/3/32/3 | 12 / 15 (0.7530) | 10 / 13 (0.7497) | 12 / 15 (0.7597) |
| EfficientDet-Seg 96/3/64/1 | 5 / 8 (0.7260) | 10 / 13 (0.7451) | 8 / 11 (0.7519) |
| EfficientDet-Seg 96/3/64/3 | 11 / 14 (0.7463) | 12 / 15 (0.7557) | 13 / 16 (0.7607) |
| EfficientDet-Seg 128/3/64/3 | 7 / 10 (0.7172) | 9 / 12 (0.7566) | 6 / 9 (0.7202) |
| EfficientDet-Seg 160/3/64/3 | 6 / 9 (0.7366) | 7 / 10 (0.7466) | 12 / 15 (0.7567) |

## Checkpoints

Trained weights for all 66 runs above: **[Google Drive](https://drive.google.com/drive/folders/1-m9j4FcX0SViESn_6-jMhQLaeHjM8cfq?usp=sharing)**

Each run has its own folder with `config.json` (the exact training configuration; `data_root` is left empty, so pass `--data-root`) and `best.pt` (a `state_dict`). Download the folder as `checkpoints/`:

```
checkpoints/
  effdet_seg_96_3_32_1_seed_17/{config.json, best.pt}
  ...
  pidnet_s_seed_73/{config.json, best.pt}
```

## Evaluation

```bash
# ID test split (8 classes): mIoU, per-class IoU / precision / recall, confusion matrix → <run>/test_metrics.json
python evaluate.py --run-dir checkpoints/effdet_seg_96_3_32_1_seed_73 --split test --data-root "<ID_ROOT>"

# ID test split per original label (Caution Zone subclass recall), per-image counts for the bootstrap
python evaluate_raw.py --run-dirs checkpoints/effdet_seg_96_3_32_1_seed_73 --per-image --data-root "<ID_ROOT>"

# OOD barrier-free dataset (6 classes) → <run>/ood_barrierfree/{metrics.json, per_image.csv, counts.npz}
python evaluate_ood.py --run-dirs checkpoints/effdet_seg_96_3_32_1_seed_{17,42,73} --data-root "<OOD_ROOT>"
```

- **Metrics:** confusion matrices are accumulated over all pixels of a split at 512 × 512 ([`seg/metrics.py`](seg/metrics.py)).
  - IoU = TP / (TP + FP + FN) per class. mIoU is the mean over all classes, Background included: 8 classes for ID, 6 for OOD.
  - Precision and recall are macro-averaged over the same classes.
- **Uncertainty:** values in the paper are mean ± standard deviation over seeds 17, 42 and 73.
  - [`scene_groups.py`](scene_groups.py) and [`grouped_bootstrap.py`](grouped_bootstrap.py) compute paired bootstrap intervals: grouped by DINOv2 scene groups on the ID test split, and by recording session on the OOD set.
  - They also report the ID mIoU after removing test frames that resemble training or validation frames.
- **Paper tables and figures:**
  - [`make_paper_tables.py`](make_paper_tables.py), [`make_paper_figures.py`](make_paper_figures.py) and [`model_complexity.py`](model_complexity.py).
  - `paper_docx/*.js` write the Word tables (`npm install` once in `paper_docx/`).
  - Each script lists its commands at the bottom of the file.

## Jetson Orin Nano Deployment

[`export_onnx.py`](export_onnx.py) exports ONNX. [`jetson_experiments/`](jetson_experiments) contains the TensorRT engine build, latency benchmark and AI-glasses demo scripts for the Jetson Orin Nano.
