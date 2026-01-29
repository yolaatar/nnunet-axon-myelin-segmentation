"""Centered Image Cropping

Crops images to a specified size (default 421x421) from the center.
Supports 2D images, RGB/RGBA, and 3D stacks in various formats.
"""

import argparse
from pathlib import Path
import numpy as np

import imageio.v3 as iio

def crop_center(arr: np.ndarray, crop_h: int = 421, crop_w: int = 421, cx: int | None = None, cy: int | None = None) -> np.ndarray:
    """
    Crops a centered region (or around provided center) from a 2D image or per-slice for a 3D stack.
    Supports grayscale (H,W), RGB/RGBA (H,W,C), stacks (Z,H,W[,C]).
    """
    if arr.ndim == 2:
        return _crop2d(arr, crop_h, crop_w, cx, cy)
    elif arr.ndim == 3:
        # Distinguish between RGB/RGBA (H,W,C) and grayscale stacks (Z,H,W)
        if arr.shape[-1] in (3, 4):  # RGB/RGBA image
            return _crop2d(arr, crop_h, crop_w, cx, cy)  # keeps channels
        else:
            # Grayscale stack (Z,H,W) - crop each slice independently
            return np.stack([_crop2d(arr[z], crop_h, crop_w, cx, cy) for z in range(arr.shape[0])], axis=0)
    elif arr.ndim == 4:
        # RGB/RGBA stack (Z,H,W,C) - crop each slice while preserving channels
        return np.stack([_crop2d(arr[z], crop_h, crop_w, cx, cy) for z in range(arr.shape[0])], axis=0)
    else:
        raise ValueError(f"Unsupported array shape {arr.shape}; expected 2D image, 3D (HWC or ZHW), or 4D (ZHWC).")

def _crop2d(img2d: np.ndarray, crop_h: int, crop_w: int, cx: int | None, cy: int | None) -> np.ndarray:
    """Crop a single 2D image around the specified center point."""
    H, W = img2d.shape[:2]
    if cx is None: cx = W // 2
    if cy is None: cy = H // 2

    # Calculate crop boundaries (end coordinate is exclusive for slicing)
    half_h = crop_h // 2
    half_w = crop_w // 2
    y0 = cy - half_h
    x0 = cx - half_w
    y1 = y0 + crop_h
    x1 = x0 + crop_w

    # Bounds check
    if y0 < 0 or x0 < 0 or y1 > H or x1 > W:
        raise ValueError(f"Crop {crop_h}x{crop_w} at center ({cx},{cy}) exceeds image bounds {H}x{W}.")

    return img2d[y0:y1, x0:x1] if img2d.ndim == 2 else img2d[y0:y1, x0:x1, :]

def process_one(input_path: Path, output_path: Path, crop_h: int, crop_w: int, cx: int | None, cy: int | None) -> None:
    arr = iio.imread(input_path)
    cropped = crop_center(arr, crop_h, crop_w, cx, cy)
    # For PNG/TIF, imageio chooses sensible writers
    iio.imwrite(output_path, cropped)
    print(f"Cropped {input_path.name} -> {output_path.name} [{cropped.shape}]")

def process_folder(folder: Path, pattern: str, out_suffix: str, crop_h: int, crop_w: int, cx: int | None, cy: int | None) -> None:
    files = sorted(folder.glob(pattern))
    if not files:
        print(f"No files matched '{pattern}' in {folder}")
        return
    for f in files:
        out = f.with_name(f.stem + out_suffix + f.suffix)
        process_one(f, out, crop_h, crop_w, cx, cy)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Centered crop to 421x421 (or custom) for PNG/TIF; supports stacks.")
    ap.add_argument("input", type=Path, help="Input file or folder")
    ap.add_argument("output", type=Path, nargs="?", help="Output file (if input is a file). Ignored for folder mode.")
    ap.add_argument("--height", "-H", type=int, default=421, help="Crop height (default 421)")
    ap.add_argument("--width", "-W", type=int, default=421, help="Crop width (default 421)")
    ap.add_argument("--cx", type=int, default=None, help="Center X (default: image center)")
    ap.add_argument("--cy", type=int, default=None, help="Center Y (default: image center)")
    ap.add_argument("--pattern", type=str, default="*.png", help="Folder mode: glob pattern (default: *.png)")
    ap.add_argument("--suffix", type=str, default="_crop421", help="Folder mode: suffix added before extension")
    args = ap.parse_args()

    if args.input.is_file():
        if args.output is None:
            raise SystemExit("Please provide an output path when input is a file.")
        process_one(args.input, args.output, args.height, args.width, args.cx, args.cy)
    elif args.input.is_dir():
        process_folder(args.input, args.pattern, args.suffix, args.height, args.width, args.cx, args.cy)
    else:
        raise SystemExit(f"Input not found: {args.input}")