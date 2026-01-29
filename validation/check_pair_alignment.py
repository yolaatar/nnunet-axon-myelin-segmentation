"""Training/Validation Pair Alignment Checker

Validates that image-mask pairs are properly aligned by comparing edge maps.
Generates visual overlays for pairs with low alignment scores (IoU < 0.05).
"""

import os
import glob
import numpy as np
from PIL import Image
import json

# Source data folders
ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "dataset_nnunet", "data", "patched_data"))
TRAIN_IMG_DIR = os.path.join(ROOT, "Train", "images")
TRAIN_LBL_DIR = os.path.join(ROOT, "Train", "labels")
VAL_IMG_DIR = os.path.join(ROOT, "Validation", "images")
VAL_LBL_DIR = os.path.join(ROOT, "Validation", "labels")

# Output for visualization
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "screenshots", "pair_alignment")
os.makedirs(OUT_DIR, exist_ok=True)

MASK_CENTERS = np.array([0, 128, 255], dtype=np.int16)  # bg, myelin, axon


def read_png(path: str) -> np.ndarray:
    im = Image.open(path)
    if im.mode == "RGBA":
        im = im.convert("RGB")
    return np.array(im)


def to_grayscale_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        out = arr
    else:
        out = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])
    return np.clip(out, 0, 255).astype(np.uint8)


def map_mask_to_ids(mask_uint8: np.ndarray, centers: np.ndarray = MASK_CENTERS) -> np.ndarray:
    m = mask_uint8.astype(np.int16)
    diffs = np.abs(m[..., None] - centers[None, None, :])
    ids = np.argmin(diffs, axis=-1).astype(np.uint8)
    return ids


def edge_map_image(gray: np.ndarray, percentile: float = 85.0) -> np.ndarray:
    """Extract edges from grayscale image using gradient magnitude."""
    gx = np.zeros_like(gray, dtype=np.float32)
    gy = np.zeros_like(gray, dtype=np.float32)
    # Compute gradients in x and y directions
    gx[:, 1:] = np.abs(np.diff(gray.astype(np.float32), axis=1))
    gy[1:, :] = np.abs(np.diff(gray.astype(np.float32), axis=0))
    mag = np.sqrt(gx * gx + gy * gy)
    thr = np.percentile(mag, percentile)
    edges = mag >= thr
    return edges


def edge_map_mask(ids: np.ndarray) -> np.ndarray:
    ex = np.zeros_like(ids, dtype=bool)
    ey = np.zeros_like(ids, dtype=bool)
    ex[:, 1:] = ids[:, 1:] != ids[:, :-1]
    ey[1:, :] = ids[1:, :] != ids[:-1, :]
    return ex | ey


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def overlay_edges(gray: np.ndarray, img_edges: np.ndarray, mask_edges: np.ndarray) -> np.ndarray:
    """Create RGB visualization with image edges in red and mask edges in green."""
    h, w = gray.shape
    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
    # Color-code edges: red for image, green for mask
    rgb[img_edges, 0] = 255
    rgb[img_edges, 1] = 0
    rgb[img_edges, 2] = 0

    rgb[mask_edges, 0] = 0
    rgb[mask_edges, 1] = 255
    rgb[mask_edges, 2] = 0
    return rgb


def best_alignment_iou(img_g: np.ndarray, msk_ids: np.ndarray):
    img_edges = edge_map_image(img_g)
    variants = {
        "orig": msk_ids,
        "flip_lr": np.fliplr(msk_ids),
        "flip_ud": np.flipud(msk_ids),
        "flip_both": np.flipud(np.fliplr(msk_ids)),
    }
    best = ("orig", iou(img_edges, edge_map_mask(variants["orig"])))
    for name, ids in variants.items():
        sc = iou(img_edges, edge_map_mask(ids))
        if sc > best[1]:
            best = (name, sc)
    return best, img_edges, edge_map_mask(variants[best[0]]), variants[best[0]]


def check_dir(img_dir: str, lbl_dir: str, split_name: str) -> list:
    """Check alignment for all image-mask pairs in a directory."""
    # Match image_N.png with mask_N.png by index
    images = sorted(glob.glob(os.path.join(img_dir, "image_*.png")))
    results = []
    for im_path in images:
        stem = os.path.splitext(os.path.basename(im_path))[0]
        idx = stem.split("_", 1)[1]
        mask_path = os.path.join(lbl_dir, f"mask_{idx}.png")
        if not os.path.exists(mask_path):
            results.append((split_name, im_path, None, None))
            continue

        img_g = to_grayscale_uint8(read_png(im_path))
        msk_ids = map_mask_to_ids(to_grayscale_uint8(read_png(mask_path)))

        if img_g.shape != msk_ids.shape:
            results.append((split_name, im_path, mask_path, -1.0))
            continue

        (variant_name, score), img_edges, mask_edges, best_ids = best_alignment_iou(img_g, msk_ids)

        # Save visualization for low scores
        if score < 0.05:
            vis = overlay_edges(img_g, img_edges, mask_edges)
            out_name = f"{split_name}_{stem}_score_{score:.3f}_best_{variant_name}.png"
            Image.fromarray(vis).save(os.path.join(OUT_DIR, out_name))

        results.append((split_name, im_path, mask_path, score, variant_name))
    return results


def main():
    all_results = []
    all_results += check_dir(TRAIN_IMG_DIR, TRAIN_LBL_DIR, "train")
    all_results += check_dir(VAL_IMG_DIR, VAL_LBL_DIR, "val")

    # Sort by score ascending (None last)
    def sort_key(r):
        split, im, msk, score, variant_name = r
        return (score is None, score if score is not None else 1e9)

    all_results.sort(key=sort_key)

    print("Pair alignment (IoU of edges):")
    print("split, image, mask, score, best_variant")
    for split, im, msk, score, variant_name in all_results:
        print(f"{split}, {os.path.basename(im)}, {os.path.basename(msk) if msk else 'MISSING'}, {score}, {variant_name}")

    bad = [r for r in all_results if (r[3] is None) or (r[3] >= 0 and r[3] < 0.05)]
    print(f"\nFlagged pairs (missing or IoU < 0.05): {len(bad)}")
    print(f"Visualizations saved to: {OUT_DIR}")

    # Write suggested flip rules where a non-orig variant is best
    suggestions = {"train": {}, "val": {}}
    for split, im, msk, score, variant_name in all_results:
        if variant_name != "orig":
            stem = os.path.splitext(os.path.basename(im))[0]  # image_N
            suggestions[split][stem] = variant_name
    out_json = os.path.join(OUT_DIR, "flip_suggestions.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(suggestions, f, indent=2)
    print(f"Flip suggestions written to: {out_json}")


if __name__ == "__main__":
    main()
