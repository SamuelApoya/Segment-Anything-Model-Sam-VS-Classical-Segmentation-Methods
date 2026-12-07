# Segment Anything (SAM) vs. Classical Segmentation Methods

**Research question:** Under what image conditions does Meta's Segment Anything Model (SAM) outperform classical segmentation methods, and when are classical methods still competitive?

We compare **SAM (ViT-B)** against two classical methods, **GrabCut** and **Watershed**, on single-object segmentation. We measure accuracy (IoU, Dice) and runtime, then break the results down by five image conditions: contrast, background texture, object size, occlusion and image quality. A separate robustness experiment adds synthetic noise, blur, darkening and lower resolution to a sample of images.

---

## Table of contents
1. [Dataset and splits](#dataset-and-splits)
2. [Methods](#methods)
3. [Evaluation](#evaluation)
4. [Results](#results)
5. [Hypothesis vs. findings](#hypothesis-vs-findings)
6. [Repository structure](#repository-structure)
7. [Setup](#setup)
8. [How to reproduce](#how-to-reproduce)
9. [Limitations](#limitations)
10. [Team contributions](#team-contributions)

---

## Dataset and splits

- **ECSSD** (Extended Complex Scene Saliency Dataset): 1,000 natural images (`data/images/*.jpg`), each with a binary mask of its main object drawn by hand (`data/masks/*.png`).
- Shuffled with `random.seed(42)` and split **70 / 30**:
  - **Dev set:** 700 images ([`dev_split.csv`](dev_split.csv)), used only for tuning parameters.
  - **Test set:** 300 images ([`test_split.csv`](test_split.csv)), used once for the final results.

---

## Methods

All three methods get the same kind of help: a guess that the object is near the centre of the image. None of them sees the ground truth at test time.

| Method | How it works | Prompt / initialisation | Tuned settings (on the dev set) |
|---|---|---|---|
| **GrabCut** | Iterative graph cut with colour models (Gaussian mixtures) for object and background | A rectangle covering the image minus a border | `padding = 0.04`, `iterations = 15` (dev IoU 0.621) |
| **Watershed** | Flood-fills outward from seed regions over the blurred image | Object seed: a box in the centre; background seed: a band along the image border | `blur = 11`, `foreground size = 0.20`, `border = 0.02` (dev IoU 0.488) |
| **SAM ViT-B** | Pretrained transformer: an image encoder plus a decoder that turns a prompt into a mask; no fine-tuning | One positive click at the image centre; the first of SAM's three output masks is kept | (none) |

- GrabCut and Watershed were tuned with a broad grid search, then a finer one around the best result ([`segmentation.ipynb`](segmentation.ipynb), saved in `*_tuning_results.csv`).
- SAM inference is in [`SAM.ipynb`](SAM.ipynb). The test-set masks are in `outputs/SAM_lightweight_proper/` (JPG) and `outputs/SAM_pngs/` (the same masks as PNG).
- > ⚠️ `outputs/SAM_lightweight/` comes from an earlier run with a logic error. **Do not use it.** All results use `SAM_pngs`.

---

## Evaluation

### Metrics ([`evaluation.py`](evaluation.py))
- **IoU:** |P ∩ G| / |P ∪ G|
- **Dice:** 2|P ∩ G| / (|P| + |G|)
- **Runtime:** seconds per image ([`runtime.py`](runtime.py))

Masks are thresholded at 127. If both the prediction and the ground truth are empty, the score is 1.0.

### Image conditions
Each condition is computed from the image and its ground-truth mask, so its value is the same for every method.

| Condition | Measure | Low → High means |
|---|---|---|
| **Contrast** | CIE Lab ΔE between the average object colour and the average background colour | the object blends in → the object stands out |
| **Texture** | Average Sobel gradient strength over background pixels | plain background → busy background |
| **Size** | Object area ÷ image area | small object → large object |
| **Occlusion** (proxy) | 1 − solidity (object area ÷ convex hull area). ECSSD has no occlusion labels, so this is a proxy: hidden objects tend to be split up or have chunks missing | whole, compact object → split or partly hidden object |
| **Quality** | Variance of the Laplacian (sharpness) | blurry → sharp |

### Analysis
1. **Buckets:** each condition is split into three equal groups of 100 test images (low, medium, high).
2. **Significance tests:** for each bucket, we compare SAM against each classical method on the same images:
   - the average IoU gap (SAM − classical), with a 95% bootstrap confidence interval (10,000 resamples);
   - a paired Wilcoxon signed-rank test, with Holm correction across all tests.
   - A method **wins** if the adjusted p < 0.05 and the confidence interval doesn't include 0.
   - Methods are **competitive** if the whole confidence interval lies within ±0.10 IoU.
3. **Crossover:** each condition is split into 5 finer groups. The **crossover threshold** is the value where the gap changes sign. It counts as *clean* only if the sign changes exactly once.

---

## Results
Test set, n = 300. The full tables are in [`results/`](results).

### Overall

| Method | Mean IoU | Median IoU | Mean Dice | % images with IoU < 0.5 |
|---|---|---|---|---|
| **SAM ViT-B** | 0.613 | **0.785** | 0.674 | 33% |
| **GrabCut** | **0.617** | 0.700 | **0.712** | 33% |
| **Watershed** | 0.458 | 0.431 | 0.593 | 58% |

- **SAM vs GrabCut:** no significant difference overall (gap −0.003, 95% CI [−0.050, 0.044]).
- **SAM vs Watershed:** SAM is significantly better (+0.155, 95% CI [0.118, 0.192], p < 1e-11).
- **Why SAM's mean is lower than its median:** 22 test images score IoU = 0, because a single click at the centre sometimes selects the wrong object.

### Mean IoU by condition bucket

| Condition | Bucket | SAM | GrabCut | Watershed |
|---|---|---|---|---|
| Contrast | low | **0.639** | 0.505 | 0.402 |
| | medium | 0.537 | **0.616** | 0.436 |
| | high | 0.664 | **0.729** | 0.536 |
| Texture | low | **0.701** | 0.672 | 0.495 |
| | medium | 0.586 | **0.622** | 0.449 |
| | high | 0.553 | **0.557** | 0.431 |
| Size | low | 0.403 | **0.459** | 0.318 |
| | medium | **0.691** | 0.667 | 0.517 |
| | high | **0.746** | 0.724 | 0.539 |
| Occlusion | low | **0.717** | 0.639 | 0.538 |
| | medium | 0.642 | **0.649** | 0.447 |
| | high | 0.481 | **0.563** | 0.390 |
| Quality | low (blurry) | **0.695** | 0.627 | 0.488 |
| | medium | 0.568 | **0.657** | 0.447 |
| | high (sharp) | **0.577** | 0.566 | 0.440 |

![IoU by condition](results/iou_by_condition.png)

### Where SAM wins and where classical methods are competitive
- **SAM vs GrabCut:** SAM wins significantly in only one bucket: **low contrast**, by +0.134 IoU (95% CI [0.060, 0.210], adjusted p = 0.017). In every other bucket the difference is not significant.
- **SAM vs Watershed:** SAM wins significantly in 12 of 15 buckets. The exceptions are medium contrast, small objects and high occlusion.

### Crossover thresholds (SAM vs GrabCut)

| Condition | Threshold | Below the threshold | Above the threshold |
|---|---|---|---|
| **Contrast** | ΔE ≈ 14 | SAM better (+0.21 IoU) | GrabCut equal or better (−0.02) |
| **Occlusion** | 1 − solidity ≈ 0.17 | SAM better (+0.11) | GrabCut better (−0.04) |

Texture, size and quality change sign several times, so there's no consistent crossover for them.

![SAM gap vs condition](results/sam_gap_vs_condition.png)

### Runtime (300 test images)

| Method | Hardware | Seconds per image | Images per second |
|---|---|---|---|
| Watershed | CPU | **0.005** | 217 |
| SAM ViT-B | GPU (RTX 3050 Laptop) | 0.78 (encoder 0.77 + decoder 0.01) | 1.3 |
| GrabCut | CPU | 2.2 | 0.45 |
| SAM ViT-B | CPU | 6.0 | 0.17 |

### Robustness to synthetic degradation ([`Image_Analysis.ipynb`](Image_Analysis.ipynb))
A random sample of 30 test images was degraded at three severity levels with Gaussian noise, blur, lower brightness and lower resolution. Mean IoU at the strongest level:

| Degradation | SAM | GrabCut | Watershed |
|---|---|---|---|
| Original | 0.753 | 0.646 | 0.507 |
| Noise (level 3) | 0.447 | **0.077** | 0.464 |
| Blur (level 3) | 0.657 | 0.633 | 0.470 |
| Brightness (level 3) | 0.670 | 0.631 | 0.498 |
| Resolution (level 3) | 0.638 | 0.642 | 0.484 |

- Noise is the most damaging degradation by far. GrabCut collapses under it.
- Watershed loses the least of its own baseline, partly because it blurs the image heavily before segmenting.

---

## Hypothesis vs. findings

| We expected… | We found… |
|---|---|
| SAM ahead by 15–25 IoU points under low contrast | ✅ Partly: +13 IoU over GrabCut and +24 over Watershed in the low-contrast bucket, and +21 over GrabCut in the lowest-contrast fifth of images |
| SAM ahead under high texture (clutter) | ❌ No significant difference from GrabCut; all methods drop on busy backgrounds |
| SAM ahead under occlusion | ❌ The opposite: SAM drops the most under heavy occlusion, because one centre click often captures only one piece of the object |
| Classical methods competitive on simple, high-contrast scenes | ✅ GrabCut is as good as or better than SAM above contrast ΔE ≈ 14 |
| Classical methods much faster, with no GPU needed | ✅ Watershed is over 100 times faster than SAM on a GPU. GrabCut on CPU is about 3 times slower than SAM on a GPU but about 3 times faster than SAM on CPU |
| A crossover threshold for at least one condition | ✅ Found for contrast (ΔE ≈ 14) and occlusion (≈ 0.17) |

---

## Repository structure

```
.
├── data/
│   ├── images/                  # 1,000 ECSSD images (.jpg)
│   └── masks/                   # ground-truth masks (.png)
├── dev_split.csv / test_split.csv
├── segmentation.ipynb           # data split, GrabCut & Watershed: implementation, tuning, test masks, IoU
├── SAM.ipynb                    # SAM ViT-B inference on the test set, IoU
├── Image_Analysis.ipynb         # synthetic degradation robustness + failure cases
├── evaluation.py                # IoU/Dice, 5 conditions, buckets, significance, crossover
├── runtime.py                   # per-image runtime benchmark (CPU / CUDA)
├── outputs/
│   ├── grabcut/                 # GrabCut test masks
│   ├── watershed/               # Watershed test masks
│   ├── SAM_lightweight_proper/  # SAM test masks (.jpg)
│   ├── SAM_pngs/                # same masks as .png (used for evaluation)
│   └── SAM_lightweight/         # ⚠️ old run with a logic error, not used
├── results/                     # all CSVs and plots from evaluation.py / runtime.py
├── grabcut_tuning_results.csv, watershed_*_results.csv
└── test_iou_results.csv, sam_test_iou_results.csv
```

### Files in `results/`

| File | Contents |
|---|---|
| `per_image_metrics_and_conditions.csv` | For each image: IoU and Dice per method, the five condition values and their buckets |
| `overall_metrics.csv` | Mean, standard deviation, median and share of images below 0.5, for each method and metric |
| `metrics_by_condition_bucket.csv` | Mean IoU and Dice per method in each condition bucket |
| `significance_by_bucket.csv` | IoU gaps, confidence intervals, Wilcoxon and Holm-adjusted p-values, winner, competitive flag |
| `gap_by_fine_bin.csv`, `crossover_thresholds.csv` | The 5-group crossover analysis |
| `runtime_cpu.csv`, `runtime_cuda.csv`, `runtime_summary.csv` | Runtime per image and in summary |
| `iou_by_condition.png`, `dice_by_condition.png`, `sam_gap_vs_condition.png` | Charts |

---

## Setup

```bash
git clone https://github.com/SamuelApoya/Segment-Anything-Model-Sam-VS-Classical-Segmentation-Methods.git
cd Segment-Anything-Model-Sam-VS-Classical-Segmentation-Methods

pip install opencv-python numpy pandas scipy matplotlib tqdm torch torchvision
pip install git+https://github.com/facebookresearch/segment-anything.git
```

SAM checkpoint (about 375 MB; it isn't committed to the repo):
```bash
mkdir -p checkpoints
wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```
A CUDA GPU is optional but strongly recommended for SAM.

---

## How to reproduce

```bash
# 1. GrabCut & Watershed: run segmentation.ipynb   -> outputs/grabcut, outputs/watershed
# 2. SAM:                 run SAM.ipynb            -> outputs/SAM_lightweight_proper, outputs/SAM_pngs

# 3. Runtime (writes results/runtime_<device>.csv)
python runtime.py --device cpu
python runtime.py --methods SAM --device cuda

# 4. Metrics, conditions, statistics, plots (writes results/)
python evaluation.py
```

---

## Limitations
- **Prompting:** SAM gets a single click at the image centre, so off-centre objects can fail completely (IoU = 0). A box prompt taken from the ground truth reaches about 0.9 IoU, but that gives SAM the answer's location, so it isn't a fair comparison with the classical methods and isn't reported here.
- **Occlusion is a proxy:** it's based on shape, not real occlusion labels, and it's partly linked to object size (Spearman ρ = −0.34).
- **Natural vs synthetic quality:** the quality condition measures the sharpness of the original images. Synthetic degradations are covered separately in `Image_Analysis.ipynb`, on 30 images only.
- **Reproducibility:** GrabCut gives slightly different masks on each run. Re-running Watershed on another OpenCV version gives about 0.90 mask agreement with the saved masks. Runtimes depend on the hardware.
- **One dataset:** ECSSD mostly contains a single prominent object per image.

---

## Team contributions
- **Samuel Apoya:** dataset setup and dev/test split; GrabCut and Watershed implementation, tuning and test predictions.
- **Harrison:** SAM pipeline (`SAM.ipynb`), test-set masks and SAM IoU.
- **Ryan:** synthetic degradation robustness experiments and failure-case analysis (`Image_Analysis.ipynb`).
- **Matsya:** evaluation metrics (IoU, Dice) and condition-bucketing scripts (`evaluation.py`): contrast, texture, size, occlusion and quality measures; significance testing and crossover analysis; runtime benchmark (`runtime.py`).
