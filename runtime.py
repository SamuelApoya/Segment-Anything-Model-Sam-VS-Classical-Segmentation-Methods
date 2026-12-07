"""
Runtime benchmark for SAM, GrabCut and Watershed on the 300-image test split.

Each method is re-run with exactly the settings that produced the saved masks:
    GrabCut   : best (padding, iterations) from grabcut_tuning_results.csv
    Watershed : best (blur, foreground, border) from watershed_tuning_results.csv
    SAM       : ViT-B checkpoint, one positive point at the image centre,
                first of the three multimask outputs (masks[0]).
                This reproduces outputs/SAM_lightweight_proper exactly.

Timing covers only the segmentation call (image already loaded in memory),
measured with time.perf_counter(). For SAM we report the image encoder
(set_image) and the prompt decoder (predict) separately, since in practice the
encoder runs once per image and the decoder once per prompt. Model loading is
excluded. One warm-up image is run first and not timed. On CUDA we synchronize
before stopping the clock.

As a sanity check, every re-run mask is compared to the saved mask (IoU);
mean agreement should be ~1.0.

Usage:
    python runtime.py                         # all methods, SAM on GPU if available
    python runtime.py --device cpu            # SAM on CPU
    python runtime.py --methods GrabCut Watershed
    python runtime.py --checkpoint path/to/sam_vit_b_01ec64.pth

Output: results/runtime_<device>.csv  (one row per image per method)
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "data" / "images"
RESULTS_DIR = ROOT / "results"
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "sam_vit_b_01ec64.pth"
SAVED_MASKS = {
    "SAM": ROOT / "outputs" / "SAM_pngs",
    "GrabCut": ROOT / "outputs" / "grabcut",
    "Watershed": ROOT / "outputs" / "watershed",
}


# Same implementations as segmentation.ipynb ---------------------------------
def run_grabcut(image, padding=0.1, iterations=5):
    height, width = image.shape[:2]
    px, py = int(padding * width), int(padding * height)
    rect = (px, py, width - 2 * px, height - 2 * py)
    mask = np.zeros((height, width), dtype=np.uint8)
    bg_model = np.zeros((1, 65), dtype=np.float64)
    fg_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(image, mask, rect, bg_model, fg_model, iterations, cv2.GC_INIT_WITH_RECT)
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def run_watershed(image, blur_size=7, foreground_size=0.10, border_size=0.05):
    height, width = image.shape[:2]
    blurred = cv2.GaussianBlur(image, (blur_size, blur_size), 0)
    markers = np.zeros((height, width), dtype=np.int32)
    border = max(1, int(border_size * min(height, width)))
    markers[:border, :] = 1
    markers[-border:, :] = 1
    markers[:, :border] = 1
    markers[:, -border:] = 1
    center_h = max(1, int(foreground_size * height))
    center_w = max(1, int(foreground_size * width))
    cy, cx = height // 2, width // 2
    markers[cy - center_h // 2:cy + (center_h + 1) // 2,
            cx - center_w // 2:cx + (center_w + 1) // 2] = 2
    markers = cv2.watershed(blurred, markers)
    return np.where(markers == 2, 255, 0).astype(np.uint8)


def iou(a, b):
    a, b = a > 127, b > 127
    union = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / union if union else 1.0


def best_params():
    gc = pd.read_csv(ROOT / "grabcut_tuning_results.csv")
    gc = gc.loc[gc["mean_iou"].idxmax()]
    ws = pd.read_csv(ROOT / "watershed_tuning_results.csv")
    ws = ws.loc[ws["mean_iou"].idxmax()]
    return (
        dict(padding=float(gc["padding"]), iterations=int(gc["iterations"])),
        dict(blur_size=int(ws["blur_size"]), foreground_size=float(ws["foreground_size"]),
             border_size=float(ws["border_size"])),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["GrabCut", "Watershed", "SAM"])
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--limit", type=int, default=None, help="only time the first N test images")
    args = parser.parse_args()

    filenames = list(pd.read_csv(ROOT / "test_split.csv")["filename"])
    if args.limit:
        filenames = filenames[: args.limit]
    images = {f: cv2.imread(str(IMAGE_DIR / f)) for f in filenames}

    gc_params, ws_params = best_params()
    rows = []
    device = "cpu"

    def record(method, f, seconds, pred, extra=None):
        saved = cv2.imread(str(SAVED_MASKS[method] / f"{Path(f).stem}.png"), cv2.IMREAD_GRAYSCALE)
        row = {"image": f"{Path(f).stem}.png", "method": method, "device": dev_label(method),
               "seconds": seconds, "agreement_with_saved_mask": iou(pred, saved)}
        row.update(extra or {})
        rows.append(row)

    def dev_label(method):
        return device if method == "SAM" else "cpu"

    if "GrabCut" in args.methods:
        print(f"GrabCut {gc_params}")
        run_grabcut(images[filenames[0]], **gc_params)  # warm-up
        for f in filenames:
            t = time.perf_counter()
            pred = run_grabcut(images[f], **gc_params)
            record("GrabCut", f, time.perf_counter() - t, pred)

    if "Watershed" in args.methods:
        print(f"Watershed {ws_params}")
        run_watershed(images[filenames[0]], **ws_params)  # warm-up
        for f in filenames:
            t = time.perf_counter()
            pred = run_watershed(images[f], **ws_params)
            record("Watershed", f, time.perf_counter() - t, pred)

    if "SAM" in args.methods:
        import torch
        from segment_anything import SamPredictor, sam_model_registry

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        sam = sam_model_registry["vit_b"](checkpoint=args.checkpoint).to(device).eval()
        predictor = SamPredictor(sam)
        sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
        print(f"SAM ViT-B on {device}"
              + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

        def sam_segment(rgb):
            h, w = rgb.shape[:2]
            sync()
            t0 = time.perf_counter()
            predictor.set_image(rgb)
            sync()
            t1 = time.perf_counter()
            masks, _, _ = predictor.predict(point_coords=np.array([[w // 2, h // 2]]),
                                            point_labels=np.array([1]), multimask_output=True)
            sync()
            t2 = time.perf_counter()
            return (masks[0] * 255).astype(np.uint8), t1 - t0, t2 - t1

        with torch.inference_mode():
            sam_segment(cv2.cvtColor(images[filenames[0]], cv2.COLOR_BGR2RGB))  # warm-up
            for i, f in enumerate(filenames, 1):
                rgb = cv2.cvtColor(images[f], cv2.COLOR_BGR2RGB)
                pred, enc, dec = sam_segment(rgb)
                record("SAM", f, enc + dec, pred, {"encoder_seconds": enc, "decoder_seconds": dec})
                if i % 25 == 0:
                    print(f"  SAM {i}/{len(filenames)}", flush=True)

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"runtime_{device if 'SAM' in args.methods else 'cpu'}.csv"
    if out.exists():  # merge with previous runs of other methods on this device
        old = pd.read_csv(out)
        df = pd.concat([old[~old["method"].isin(df["method"].unique())], df], ignore_index=True)
    df.to_csv(out, index=False)

    summary = df.groupby(["method", "device"]).agg(
        n=("seconds", "size"),
        mean_seconds=("seconds", "mean"),
        median_seconds=("seconds", "median"),
        total_seconds=("seconds", "sum"),
        mean_agreement=("agreement_with_saved_mask", "mean"),
    )
    print(summary.to_string())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
