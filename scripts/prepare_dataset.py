"""nnU-Net Dataset Preparation

Converts PNG images and masks to NIfTI format with proper nnU-Net folder structure.
Handles both 3-class (background/myelin/axon) and binary (axon vs background) modes.
"""

import os, glob
import numpy as np
from PIL import Image
import SimpleITK as sitk
import json

# --------- Configuration (adjust as needed) ----------
# Label mode: '3c' for 3-class (bg/myelin/axon) or 'bin' for binary (axon vs bg)
LABEL_MODE = "3c"

# Expected grayscale centers for masks (adjust if yours differ)
MASK_CENTERS = np.array([0, 128, 255], dtype=np.int16)  # bg, myelin, axon

# Paths to PNG data directories
out_raw_base  = "../dataset_nnunet/data/patched_data/"
train_img_dir = os.path.join(out_raw_base, "Train/images")   # 36 PNG
train_lbl_dir = os.path.join(out_raw_base, "Train/labels")   # 36 PNG
val_img_dir   = os.path.join(out_raw_base, "Validation/images")     # 16 PNG
val_lbl_dir   = os.path.join(out_raw_base, "Validation/labels")     # 16 PNG (not used here)
# -----------------------------

imagesTr = os.path.join(out_raw_base, "imagesTr")
labelsTr = os.path.join(out_raw_base, "labelsTr")
imagesTs = os.path.join(out_raw_base, "imagesTs")
labelsTs = os.path.join(out_raw_base, "labelsTs")
os.makedirs(imagesTr, exist_ok=True)
os.makedirs(labelsTr, exist_ok=True)
os.makedirs(imagesTs, exist_ok=True)
os.makedirs(labelsTs, exist_ok=True)

def read_png(path: str) -> np.ndarray:
    im = Image.open(path)
    # Convert RGBA -> RGB
    if im.mode == "RGBA":
        im = im.convert("RGB")
    arr = np.array(im)
    return arr

def to_grayscale_uint8(arr: np.ndarray) -> np.ndarray:
    # arr: HxW or HxWxC
    if arr.ndim == 2:
        out = arr
    else:
        # RGB -> grayscale (luminance)
        out = (0.299 * arr[...,0] + 0.587 * arr[...,1] + 0.114 * arr[...,2])
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out

def map_mask_to_ids(mask_uint8: np.ndarray, centers: np.ndarray = MASK_CENTERS) -> np.ndarray:
    # Robust nearest-value snapping to 3 classes: 0 (bg), 1 (myelin), 2 (axon)
    m = mask_uint8.astype(np.int16)
    diffs = np.abs(m[..., None] - centers[None, None, :])
    ids = np.argmin(diffs, axis=-1).astype(np.uint8)
    return ids

def to_label_ids(arr: np.ndarray) -> np.ndarray:
    # Accept RGB or grayscale; convert to grayscale then snap to class IDs
    g = to_grayscale_uint8(arr)
    ids = map_mask_to_ids(g)
    if LABEL_MODE == "bin":
        # Binary axon vs background: axon = (myelin or axon) -> 1
        ids = (ids > 0).astype(np.uint8)
    return ids

def write_nii_2d(arr2d: np.ndarray, out_path: str, is_label: bool):
    vol = arr2d[np.newaxis, ...]  # (1, H, W)
    img = sitk.GetImageFromArray(vol)  # z,y,x
    img.SetSpacing((1.0, 1.0, 1.0))
    img = sitk.Cast(img, sitk.sitkUInt8 if is_label else sitk.sitkFloat32)
    sitk.WriteImage(img, out_path)

def paired_files(img_dir, lbl_dir):
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.png")))
    pairs = []
    for im in imgs:
        base = os.path.basename(im)
        # Try identical filename first
        candidates = [os.path.join(lbl_dir, base)]
        stem, ext = os.path.splitext(base)
        # Common suffix variants for masks
        candidates += [
            os.path.join(lbl_dir, f"{stem}_mask{ext}"),
            os.path.join(lbl_dir, f"{stem}-mask{ext}"),
            os.path.join(lbl_dir, f"{stem} mask{ext}"),
        ]
        # Map image_N.png -> mask_N.png
        if stem.startswith("image_"):
            idx = stem.split("_", 1)[1]
            candidates.append(os.path.join(lbl_dir, f"mask_{idx}{ext}"))
        lb = next((c for c in candidates if os.path.exists(c)), None)
        if lb is None:
            raise FileNotFoundError(f"Missing label for {base}. Tried: {candidates}")
        pairs.append((im, lb))
    return pairs

def write_dataset_json(root_dir: str, train_count: int, val_count: int):
    # nnU-Net style dataset.json
    labels_map_3c = {"background": 0, "myelin": 1, "axon": 2}
    labels_map_bin = {"background": 0, "axon": 1}
    labels = labels_map_3c if LABEL_MODE == "3c" else labels_map_bin

    imagesTr = os.path.join(root_dir, "imagesTr")
    labelsTr = os.path.join(root_dir, "labelsTr")
    imagesTs = os.path.join(root_dir, "imagesTs")

    # Build training and test lists with relative paths
    train_entries = []
    for fn in sorted(glob.glob(os.path.join(imagesTr, "*_0000.nii.gz"))):
        case = os.path.basename(fn).replace("_0000.nii.gz", "")
        lbl = os.path.join(labelsTr, f"{case}.nii.gz")
        if os.path.exists(lbl):
            train_entries.append({"image": f"./imagesTr/{case}_0000.nii.gz", "label": f"./labelsTr/{case}.nii.gz"})

    test_entries = []
    for fn in sorted(glob.glob(os.path.join(imagesTs, "*_0000.nii.gz"))):
        case = os.path.basename(fn).replace("_0000.nii.gz", "")
        test_entries.append(f"./imagesTs/{case}_0000.nii.gz")

    dataset = {
        # nnU-Net v2 required keys
        "channel_names": {"0": "grayscale"},
        "labels": labels,
        "numTraining": len(train_entries),
        "file_ending": ".nii.gz",
        # Additional metadata (ignored by nnU-Net but useful for humans)
        "name": "MikulaDRG",
        "description": "DRG EM segmentation",
        "tensorImageSize": "3D",
        "modality": {"0": "grayscale"},
        "numTest": len(test_entries),
        "training": train_entries,
        "test": test_entries
    }

    out_path = os.path.join(root_dir, "dataset.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    print(f"Wrote dataset.json at: {out_path}")

# ---- TRAIN ----
train_pairs = []
try:
    train_pairs = paired_files(train_img_dir, train_lbl_dir)
except FileNotFoundError as e:
    print("Warning:", e)

for i, (im_path, lb_path) in enumerate(train_pairs):
    img_arr = read_png(im_path)
    msk_arr = read_png(lb_path)

    img_g = to_grayscale_uint8(img_arr)
    msk_ids = to_label_ids(msk_arr)

    if img_g.shape != msk_ids.shape:
        raise ValueError(f"Shape mismatch {os.path.basename(im_path)}: {img_g.shape} vs {msk_ids.shape}")

    case = f"case_{i:04d}"
    write_nii_2d(img_g, os.path.join(imagesTr, f"{case}_0000.nii.gz"), is_label=False)
    write_nii_2d(msk_ids, os.path.join(labelsTr, f"{case}.nii.gz"), is_label=True)

print("Train done:", len(train_pairs))

# ---- VAL/TEST IMAGES + LABELS ----
val_pairs = []
try:
    val_pairs = paired_files(val_img_dir, val_lbl_dir)
except FileNotFoundError:
    # Fallback: images only
    val_pairs = [(p, None) for p in sorted(glob.glob(os.path.join(val_img_dir, "*.png")))]

for j, pair in enumerate(val_pairs):
    im_path, lb_path = pair
    img_arr = read_png(im_path)
    img_g = to_grayscale_uint8(img_arr)
    case = f"case_{1000 + j:04d}"
    write_nii_2d(img_g, os.path.join(imagesTs, f"{case}_0000.nii.gz"), is_label=False)
    if lb_path is not None:
        msk_arr = read_png(lb_path)
        msk_ids = to_label_ids(msk_arr)
        write_nii_2d(msk_ids, os.path.join(labelsTs, f"{case}.nii.gz"), is_label=True)

print("Val imagesTs done:", len(val_pairs))

# ---- DATASET JSON ----
write_dataset_json(out_raw_base, len(train_pairs), len(val_pairs))
