"""Prediction vs Ground Truth Alignment Checker

Validates that model predictions align properly with ground truth labels.
Generates visual overlays for cases with low edge IoU scores (< 0.05).
"""

import os
import glob
import numpy as np
import SimpleITK as sitk
from PIL import Image

PRED_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "preds_701_2d_fold0"))
GT_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "dataset_nnunet", "data", "patched_data", "labelsTs"))
OUT_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "screenshots", "pred_gt_alignment"))
os.makedirs(OUT_DIR, exist_ok=True)


def edge_map(arr: np.ndarray) -> np.ndarray:
    """Detect edges by finding pixels where adjacent labels differ."""
    ex = np.zeros_like(arr, dtype=bool)
    ey = np.zeros_like(arr, dtype=bool)
    ex[:, 1:] = arr[:, 1:] != arr[:, :-1]
    ey[1:, :] = arr[1:, :] != arr[:-1, :]
    return ex | ey


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate Intersection over Union for binary edge maps."""
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def overlay(gray: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    """Create visualization with prediction edges in red, GT edges in green."""
    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
    # Prediction edges: red, Ground truth edges: green
    rgb[e1, 0] = 255; rgb[e1, 1] = 0;   rgb[e1, 2] = 0
    rgb[e2, 0] = 0;   rgb[e2, 1] = 255; rgb[e2, 2] = 0
    return rgb


def main():
    preds = sorted(glob.glob(os.path.join(PRED_DIR, "*.nii.gz")))
    print("Case, score")
    flagged = []
    for pth in preds:
        case = os.path.basename(pth)
        gt_path = os.path.join(GT_DIR, case)
        if not os.path.exists(gt_path):
            print(f"Missing GT for {case}")
            continue

        pred_img = sitk.ReadImage(pth)
        gt_img = sitk.ReadImage(gt_path)
        pred = sitk.GetArrayFromImage(pred_img).astype(np.int32)
        gt = sitk.GetArrayFromImage(gt_img).astype(np.int32)
        if pred.ndim == 3 and pred.shape[0] == 1: pred = pred[0]
        if gt.ndim == 3 and gt.shape[0] == 1: gt = gt[0]

        if pred.shape != gt.shape:
            print(f"Shape mismatch {case}: pred {pred.shape}, gt {gt.shape}")
            flagged.append((case, -1.0))
            continue

        e_pred = edge_map(pred)
        e_gt = edge_map(gt)
        score = iou(e_pred, e_gt)
        print(f"{case}, {score:.4f}")
        if score < 0.05:
            # Create grayscale backdrop from ground truth labels
            gray = (gt.astype(np.float32) / max(1, gt.max()) * 255.0).astype(np.uint8)
            vis = overlay(gray, e_pred, e_gt)
            Image.fromarray(vis).save(os.path.join(OUT_DIR, case.replace('.nii.gz', f"_score_{score:.3f}.png")))
            flagged.append((case, score))

    print(f"\nFlagged cases: {len(flagged)}")
    print(f"Visualizations: {OUT_DIR}")


if __name__ == "__main__":
    main()
