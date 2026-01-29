"""NIfTI to PNG Converter (Images)

Converts nnU-Net NIfTI image predictions to PNG format for visualization.
Applies min-max normalization to bring values to 0-255 range.
"""

import os
import glob
import argparse
import numpy as np
import SimpleITK as sitk
from PIL import Image


def load_image_2d(nii_path: str) -> np.ndarray:
    """Load a 2D NIfTI image and return as numpy array."""
    img = sitk.ReadImage(nii_path)
    arr = sitk.GetArrayFromImage(img)
    # Expected shapes: (H, W) or (1, H, W)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Unexpected image shape {arr.shape} in {nii_path}")
    return arr.astype(np.float32)


def to_uint8_im(arr2d: np.ndarray) -> np.ndarray:
    """Normalize image to uint8 range [0-255] using min-max scaling."""
    # Handle constant images gracefully (avoid division by zero)
    a_min = float(arr2d.min())
    a_max = float(arr2d.max())
    if a_max <= a_min:
        return np.zeros_like(arr2d, dtype=np.uint8)
    norm = (arr2d - a_min) / (a_max - a_min)
    return (norm * 255.0).clip(0, 255).astype(np.uint8)


def convert_dir(input_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    nii_files = sorted(glob.glob(os.path.join(input_dir, "*_0000.nii.gz")))
    if not nii_files:
        raise SystemExit(f"No image .nii.gz files found in {input_dir}")

    print(f"Found {len(nii_files)} NIfTI image files in: {input_dir}")
    for nii in nii_files:
        case = os.path.basename(nii).replace("_0000.nii.gz", "")
        arr = load_image_2d(nii)
        img_arr = to_uint8_im(arr)
        out_png = os.path.join(output_dir, f"{case}.png")
        Image.fromarray(img_arr).save(out_png)
        print("Wrote:", out_png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert nnU-Net NIfTI images to PNG for visualization")
    ap.add_argument("input_dir", type=str, help="Directory with *_0000.nii.gz images (e.g., imagesTs)")
    ap.add_argument("output_dir", type=str, help="Directory to save PNG images")
    args = ap.parse_args()

    convert_dir(args.input_dir, args.output_dir)
