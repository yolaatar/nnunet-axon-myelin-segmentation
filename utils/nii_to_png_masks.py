"""NIfTI to PNG Converter (Masks)

Converts nnU-Net NIfTI label predictions to PNG masks with color mapping.
Supports both grayscale and RGB color output modes.
"""

import os
import glob
import argparse
import numpy as np
import SimpleITK as sitk
from PIL import Image

# Default grayscale mapping for 3-class segmentation:
# 0: background -> 0 (black)
# 1: myelin     -> 128 (gray)
# 2: axon       -> 255 (white)
GRAY_MAP = {0: 0, 1: 128, 2: 255}

# Optional RGB color mapping for visualization
# Customize these colors as needed
COLOR_MAP = {
    0: (0, 0, 0),           # background: black
    1: (160, 160, 160),     # myelin: light gray
    2: (255, 255, 255),     # axon: white
}


def load_label_2d(nii_path: str) -> np.ndarray:
    """Load a nnU-Net label NIfTI and return 2D array of ints."""
    img = sitk.ReadImage(nii_path)
    arr = sitk.GetArrayFromImage(img)
    # Expected shapes: (H, W) or (1, H, W)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Unexpected label shape {arr.shape} in {nii_path}")
    return arr.astype(np.int32)


def to_grayscale_uint8(ids_2d: np.ndarray, gray_map=GRAY_MAP) -> np.ndarray:
    out = np.zeros_like(ids_2d, dtype=np.uint8)
    for k, v in gray_map.items():
        out[ids_2d == k] = np.uint8(v)
    return out


def to_color_rgb(ids_2d: np.ndarray, color_map=COLOR_MAP) -> np.ndarray:
    h, w = ids_2d.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for k, (r, g, b) in color_map.items():
        mask = (ids_2d == k)
        out[mask] = (np.uint8(r), np.uint8(g), np.uint8(b))
    return out


def convert_dir(input_dir: str, output_dir: str, mode: str = "gray"):
    os.makedirs(output_dir, exist_ok=True)
    nii_files = sorted(glob.glob(os.path.join(input_dir, "*.nii.gz")))
    if not nii_files:
        raise SystemExit(f"No .nii.gz files found in {input_dir}")

    print(f"Found {len(nii_files)} NIfTI label files in: {input_dir}")
    for nii in nii_files:
        # Extract base name, handling .nii.gz extension properly
        case = os.path.splitext(os.path.basename(nii))[0]
        if case.endswith('.nii'):
            case = case[:-4]
        ids = load_label_2d(nii)
        if mode == "gray":
            img_arr = to_grayscale_uint8(ids)
        elif mode == "color":
            img_arr = to_color_rgb(ids)
        else:
            raise ValueError("mode must be 'gray' or 'color'")

        out_png = os.path.join(output_dir, f"{case}.png")
        Image.fromarray(img_arr).save(out_png)
        print("Wrote:", out_png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert nnU-Net NIfTI label predictions to PNG masks")
    ap.add_argument("input_dir", type=str, help="Directory with .nii.gz predictions (e.g., preds_701_2d_fold0)")
    ap.add_argument("output_dir", type=str, help="Directory to save PNG masks")
    ap.add_argument("--mode", choices=["gray", "color"], default="gray", help="Export mode: grayscale or RGB")
    args = ap.parse_args()

    convert_dir(args.input_dir, args.output_dir, args.mode)
