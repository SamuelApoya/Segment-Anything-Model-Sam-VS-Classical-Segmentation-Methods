"""
Evaluation metrics and condition bucketing for SAM vs. classical segmentation.

Metrics (per image, per method):
    - IoU  (Intersection over Union / Jaccard)
    - Dice (F1 overlap = 2|A∩B| / (|A| + |B|))

Image conditions (computed from the image + ground-truth mask only, so they are
the same for every method):
    - contrast : colour difference between object and background
                 (CIE Lab Delta-E between mean foreground and mean background colour)
    - texture  : how busy / cluttered the background is
                 (mean Sobel gradient magnitude over background pixels)
    - size     : object area as a fraction of the image
    - occlusion: proxy for occlusion / fragmentation of the object
                 (1 - solidity, where solidity = object area / convex hull area,
                  computed over all foreground pixels; also reports the number of
                  connected components). ECSSD has no occlusion labels, so this is
                  a shape-based proxy: occluded objects tend to be split into
                  pieces or have large concavities "bitten out" of them.
    - quality  : image sharpness (variance of the Laplacian of the grayscale
                 image). Low = blurry / low quality, high = sharp.

Analysis:
    1. Each condition is split into three equal-sized buckets (low / medium /
       high, tertiles over the test set); mean IoU / Dice per method per bucket.
    2. Statistical tests per bucket, for SAM vs GrabCut and SAM vs Watershed:
       paired IoU gap (SAM - classical) with a 95% bootstrap CI, a paired
       Wilcoxon signed-rank test, and Holm correction over all tests.
         winner      : "SAM" / "classical" if Holm p < 0.05 and the CI excludes 0,
                       else "no significant difference"
         competitive : True if the whole 95% CI of the gap lies within
                       +/- 0.10 IoU (the proposal's "within ~5-10 IoU points")
    3. Crossover analysis: each condition is split into 5 finer quantile bins;
       the crossover threshold is the condition value at the bin boundary where
       the mean SAM - classical gap changes sign. It is flagged clean_crossover
       only if the gap changes sign exactly once for that condition (several
       flips mean the gap is just noise around zero).
    4. If results/runtime_*.csv exist (from runtime.py), a runtime summary.

Prediction folders used (test split, 300 images):
    SAM       -> outputs/SAM_pngs  (PNG copy of outputs/SAM_lightweight_proper;
                 outputs/SAM_lightweight is NOT used: it has a known logic error)
    GrabCut   -> outputs/grabcut
    Watershed -> outputs/watershed

Run:  python evaluation.py
Outputs go to results/.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "data" / "images"
MASK_DIR = ROOT / "data" / "masks"
RESULTS_DIR = ROOT / "results"

METHODS = {
    "SAM": ROOT / "outputs" / "SAM_pngs",
    "GrabCut": ROOT / "outputs" / "grabcut",
    "Watershed": ROOT / "outputs" / "watershed",
}

CONDITIONS = ["contrast", "texture", "size", "occlusion", "quality"]
COMPARISONS = [("SAM", "GrabCut"), ("SAM", "Watershed")]
COMPETITIVE_MARGIN = 0.10
N_BOOTSTRAP = 10000
N_FINE_BINS = 5
BUCKET_LABELS = ["low", "medium", "high"]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def binarize(mask):
    return mask > 127


def calculate_iou(predicted, ground_truth):
    """IoU on binary masks. Same convention as the team's notebooks."""
    pred, gt = binarize(predicted), binarize(ground_truth)
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return intersection / union if union > 0 else 1.0


def calculate_dice(predicted, ground_truth):
    """Dice coefficient on binary masks (1.0 if both masks are empty)."""
    pred, gt = binarize(predicted), binarize(ground_truth)
    intersection = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()
    return 2 * intersection / total if total > 0 else 1.0


# --------------------------------------------------------------------------
# Image conditions
# --------------------------------------------------------------------------
def compute_contrast(image_bgr, gt):
    """Delta-E (CIE76) between mean Lab colour of object and of background."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # OpenCV 8-bit Lab: L in [0,255] -> rescale to [0,100]; a,b offset by 128
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    fg, bg = lab[gt], lab[~gt]
    if len(fg) == 0 or len(bg) == 0:
        return 0.0
    return float(np.linalg.norm(fg.mean(axis=0) - bg.mean(axis=0)))


def compute_texture(image_bgr, gt):
    """Mean Sobel gradient magnitude over background pixels (clutter)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    bg = ~gt
    return float(magnitude[bg].mean()) if bg.any() else float(magnitude.mean())


def compute_size(gt):
    """Object area as a fraction of the image area."""
    return float(gt.mean())


def compute_occlusion(gt):
    """Return (1 - solidity, number of connected components) of the object."""
    gt_u8 = gt.astype(np.uint8)
    n_labels, _ = cv2.connectedComponents(gt_u8)
    n_components = n_labels - 1  # label 0 is background

    points = cv2.findNonZero(gt_u8)
    if points is None:
        return 0.0, 0
    hull_area = cv2.contourArea(cv2.convexHull(points))
    if hull_area <= 0:
        return 0.0, n_components
    solidity = min(1.0, gt.sum() / hull_area)
    return float(1.0 - solidity), int(n_components)


def compute_quality(image_bgr):
    """Sharpness: variance of the Laplacian of the grayscale image."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def evaluate(split_csv=ROOT / "test_split.csv"):
    filenames = pd.read_csv(split_csv)["filename"]
    rows = []

    for filename in filenames:
        stem = Path(filename).stem
        image = cv2.imread(str(IMAGE_DIR / filename))
        if image is None:
            raise FileNotFoundError(IMAGE_DIR / filename)
        gt_raw = load_gray(MASK_DIR / f"{stem}.png")
        gt = binarize(gt_raw)

        occlusion, n_components = compute_occlusion(gt)
        row = {
            "image": f"{stem}.png",
            "contrast": compute_contrast(image, gt),
            "texture": compute_texture(image, gt),
            "size": compute_size(gt),
            "occlusion": occlusion,
            "quality": compute_quality(image),
            "n_components": n_components,
        }

        for method, folder in METHODS.items():
            pred = load_gray(folder / f"{stem}.png")
            if pred.shape != gt_raw.shape:
                raise ValueError(f"{method}: shape mismatch for {stem}")
            row[f"{method}_iou"] = calculate_iou(pred, gt_raw)
            row[f"{method}_dice"] = calculate_dice(pred, gt_raw)

        rows.append(row)

    df = pd.DataFrame(rows)

    # Tertile buckets (equal-count low / medium / high)
    for cond in CONDITIONS:
        df[f"{cond}_bucket"] = pd.qcut(
            df[cond].rank(method="first"), q=3, labels=BUCKET_LABELS
        )
    return df


def summarize(df):
    overall = []
    for method in METHODS:
        for metric in ["iou", "dice"]:
            col = df[f"{method}_{metric}"]
            overall.append({
                "method": method,
                "metric": metric.upper() if metric == "iou" else "Dice",
                "mean": col.mean(),
                "std": col.std(),
                "median": col.median(),
                "frac_below_0.5": (col < 0.5).mean(),
            })
    overall = pd.DataFrame(overall)

    bucket_rows = []
    for cond in CONDITIONS:
        for bucket in BUCKET_LABELS:
            sub = df[df[f"{cond}_bucket"] == bucket]
            entry = {
                "condition": cond,
                "bucket": bucket,
                "n_images": len(sub),
                "range": f"{sub[cond].min():.3f} - {sub[cond].max():.3f}",
            }
            for method in METHODS:
                entry[f"{method}_iou"] = sub[f"{method}_iou"].mean()
                entry[f"{method}_dice"] = sub[f"{method}_dice"].mean()
            bucket_rows.append(entry)
    buckets = pd.DataFrame(bucket_rows)
    return overall, buckets


def plot_buckets(buckets, metric, out_path):
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(22, 4.5), sharey=True)
    colors = {"SAM": "#4C72B0", "GrabCut": "#DD8452", "Watershed": "#55A868"}
    width = 0.26
    x = np.arange(len(BUCKET_LABELS))

    for ax, cond in zip(axes, CONDITIONS):
        sub = buckets[buckets["condition"] == cond]
        for i, method in enumerate(METHODS):
            ax.bar(x + (i - 1) * width, sub[f"{method}_{metric}"], width,
                   label=method, color=colors[method])
        ax.set_xticks(x)
        ax.set_xticklabels(BUCKET_LABELS)
        ax.set_title(cond.capitalize())
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(f"Mean {'IoU' if metric == 'iou' else 'Dice'}")
    axes[-1].legend(loc="upper right")
    fig.suptitle(f"Mean {'IoU' if metric == 'iou' else 'Dice'} by image condition (test set, n=300)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)



# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
_rng = np.random.default_rng(0)


def bootstrap_ci(diffs, n=N_BOOTSTRAP, alpha=0.05):
    diffs = np.asarray(diffs)
    idx = _rng.integers(0, len(diffs), size=(n, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return np.quantile(means, alpha / 2), np.quantile(means, 1 - alpha / 2)


def wilcoxon_p(diffs):
    diffs = np.asarray(diffs)
    if np.allclose(diffs, 0):
        return 1.0
    return float(wilcoxon(diffs).pvalue)


def holm(pvalues):
    p = np.asarray(pvalues)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def gap_row(sub, a, b):
    diffs = (sub[f"{a}_iou"] - sub[f"{b}_iou"]).to_numpy()
    lo, hi = bootstrap_ci(diffs)
    return {
        "comparison": f"{a} - {b}",
        "n_images": len(sub),
        f"{a}_iou": sub[f"{a}_iou"].mean(),
        f"{b}_iou": sub[f"{b}_iou"].mean(),
        "iou_gap": diffs.mean(),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": wilcoxon_p(diffs),
        "SAM_wins_pct": (diffs > 0).mean(),
    }


def label_rows(rows):
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p_value"])

    def winner(r):
        if r["p_holm"] < 0.05 and r["ci_low"] > 0:
            return "SAM"
        if r["p_holm"] < 0.05 and r["ci_high"] < 0:
            return "classical"
        return "no significant difference"

    df["winner"] = df.apply(winner, axis=1)
    df["competitive"] = (df["ci_low"] >= -COMPETITIVE_MARGIN) & (df["ci_high"] <= COMPETITIVE_MARGIN)
    return df


def bucket_significance(df):
    rows = []
    for a, b in COMPARISONS:
        rows.append({"condition": "overall", "bucket": "all", **gap_row(df, a, b)})
        for cond in CONDITIONS:
            for bucket in BUCKET_LABELS:
                sub = df[df[f"{cond}_bucket"] == bucket]
                rows.append({"condition": cond, "bucket": bucket, **gap_row(sub, a, b)})
    return label_rows(rows)


def crossover_analysis(df):
    bin_rows, crossovers = [], []
    for cond in CONDITIONS:
        bins = pd.qcut(df[cond].rank(method="first"), q=N_FINE_BINS, labels=False)
        for a, b in COMPARISONS:
            gaps = []
            for k in range(N_FINE_BINS):
                sub = df[bins == k]
                row = {"condition": cond, "bin": k + 1,
                       "cond_min": sub[cond].min(), "cond_max": sub[cond].max(),
                       **gap_row(sub, a, b)}
                bin_rows.append(row)
                gaps.append(row)
            n_changes = sum(np.sign(l["iou_gap"]) != np.sign(r["iou_gap"])
                            for l, r in zip(gaps[:-1], gaps[1:]))
            for left, right in zip(gaps[:-1], gaps[1:]):
                if np.sign(left["iou_gap"]) != np.sign(right["iou_gap"]):
                    threshold = (left["cond_max"] + right["cond_min"]) / 2
                    crossovers.append({
                        "condition": cond,
                        "comparison": f"{a} - {b}",
                        "threshold": threshold,
                        "below_threshold_better": "SAM" if left["iou_gap"] > 0 else b,
                        "above_threshold_better": "SAM" if right["iou_gap"] > 0 else b,
                        "gap_below": left["iou_gap"],
                        "gap_above": right["iou_gap"],
                        # one sign change = clean crossover; several = noise
                        "clean_crossover": n_changes == 1,
                    })
    bins_df = label_rows(bin_rows)
    cross_df = pd.DataFrame(crossovers, columns=[
        "condition", "comparison", "threshold", "below_threshold_better",
        "above_threshold_better", "gap_below", "gap_above", "clean_crossover"])
    return bins_df, cross_df


def plot_gaps(bins_df, crossovers, out_path):
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(22, 4.5), sharey=True)
    colors = {"SAM - GrabCut": "#DD8452", "SAM - Watershed": "#55A868"}
    for ax, cond in zip(axes, CONDITIONS):
        ax.axhspan(-COMPETITIVE_MARGIN, COMPETITIVE_MARGIN, color="grey", alpha=0.12,
                   label=f"within ±{COMPETITIVE_MARGIN:.2f}")
        ax.axhline(0, color="black", lw=0.8)
        for comp, color in colors.items():
            sub = bins_df[(bins_df["condition"] == cond) & (bins_df["comparison"] == comp)]
            centers = (sub["cond_min"] + sub["cond_max"]) / 2
            ax.plot(centers, sub["iou_gap"], "o-", color=color, label=comp)
            ax.fill_between(centers, sub["ci_low"], sub["ci_high"], color=color, alpha=0.2)
        for _, c in crossovers[crossovers["condition"] == cond].iterrows():
            if c["clean_crossover"]:
                ax.axvline(c["threshold"], color=colors[c["comparison"]], ls="--", lw=1.2)
        if cond == "quality":
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(cond.capitalize())
        ax.set_xlabel(f"{cond} (bin centre)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("IoU gap (SAM − classical)\n>0: SAM better")
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("SAM advantage across 5 quantile bins per condition (95% bootstrap CI; dashed = clean crossover)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def runtime_summary():
    frames = [pd.read_csv(p) for p in sorted(RESULTS_DIR.glob("runtime_*.csv"))
              if p.name != "runtime_summary.csv"]
    if not frames:
        return None
    rt = pd.concat(frames, ignore_index=True)
    agg = {"n_images": ("seconds", "size"),
           "mean_seconds": ("seconds", "mean"),
           "median_seconds": ("seconds", "median"),
           "total_seconds": ("seconds", "sum")}
    if "encoder_seconds" in rt:
        agg["mean_encoder_seconds"] = ("encoder_seconds", "mean")
        agg["mean_decoder_seconds"] = ("decoder_seconds", "mean")
    summary = rt.groupby(["method", "device"]).agg(**agg).reset_index()
    summary["images_per_second"] = 1 / summary["mean_seconds"]
    return summary


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    df = evaluate()
    overall, buckets = summarize(df)

    df.to_csv(RESULTS_DIR / "per_image_metrics_and_conditions.csv", index=False)
    overall.to_csv(RESULTS_DIR / "overall_metrics.csv", index=False)
    buckets.to_csv(RESULTS_DIR / "metrics_by_condition_bucket.csv", index=False)
    plot_buckets(buckets, "iou", RESULTS_DIR / "iou_by_condition.png")
    plot_buckets(buckets, "dice", RESULTS_DIR / "dice_by_condition.png")

    significance = bucket_significance(df)
    bins_df, crossovers = crossover_analysis(df)
    significance.to_csv(RESULTS_DIR / "significance_by_bucket.csv", index=False)
    bins_df.to_csv(RESULTS_DIR / "gap_by_fine_bin.csv", index=False)
    crossovers.to_csv(RESULTS_DIR / "crossover_thresholds.csv", index=False)
    plot_gaps(bins_df, crossovers, RESULTS_DIR / "sam_gap_vs_condition.png")
    runtime = runtime_summary()
    if runtime is not None:
        runtime.to_csv(RESULTS_DIR / "runtime_summary.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.precision", 4)
    print("===== OVERALL (test set, n=%d) =====" % len(df))
    print(overall.to_string(index=False))
    print("\n===== BY CONDITION BUCKET =====")
    print(buckets.to_string(index=False))
    cols = ["condition", "bucket", "comparison", "iou_gap", "ci_low", "ci_high",
            "p_holm", "winner", "competitive"]
    print("\n===== SIGNIFICANCE (IoU gap = SAM - classical) =====")
    print(significance[cols].to_string(index=False))
    print("\n===== CROSSOVER THRESHOLDS (5 bins) =====")
    print(crossovers.to_string(index=False) if len(crossovers) else "none")
    if runtime is not None:
        print("\n===== RUNTIME =====")
        print(runtime.to_string(index=False))
    print(f"\nSaved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
