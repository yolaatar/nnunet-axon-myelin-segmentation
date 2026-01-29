"""
Dice Score Evaluation

Computes Dice scores between predicted and ground-truth segmentation masks.
Uses MONAI's dice metric for standardized, reliable evaluation.
"""

import os
import glob
import argparse
import numpy as np
import torch
import SimpleITK as sitk
from monai.metrics import compute_dice

classes_3c = {0: "background", 1: "myelin", 2: "axon"}
classes_bin = {0: "background", 1: "axon"}


def compute_dice_score(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Compute Dice score using MONAI's implementation.
    
    Args:
        pred: Prediction mask (binary, as numpy array)
        target: Ground truth mask (binary, as numpy array)
    
    Returns:
        Dice score as float in [0, 1]
    """
    # Convert numpy arrays to torch tensors
    # MONAI expects shape: [batch, channel, spatial_dims...]
    pred_tensor = torch.from_numpy(pred.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    target_tensor = torch.from_numpy(target.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    
    # Compute Dice using MONAI
    dice_score = compute_dice(pred_tensor, target_tensor, ignore_empty=False)
    
    return float(dice_score.item())


def main():
    """Main evaluation routine for computing Dice scores."""
    p = argparse.ArgumentParser(
        description="Compute Dice scores between prediction and ground-truth NIfTI labels",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python eval_dice.py preds_dir gt_dir --mode 3c
  python eval_dice.py preds_dir gt_dir --mode bin
        """
    )
    p.add_argument("pred_dir", type=str, help="Directory with predicted .nii.gz files")
    p.add_argument("gt_dir", type=str, help="Directory with ground-truth .nii.gz files (same filenames)")
    p.add_argument("--mode", choices=["3c", "bin"], default="3c", 
                   help="Label mode: 3-class (background, myelin, axon) or binary (background, axon)")
    args = p.parse_args()

    classes = classes_3c if args.mode == "3c" else classes_bin

    preds = sorted(glob.glob(os.path.join(args.pred_dir, "*.nii.gz")))
    if not preds:
        raise SystemExit(f"No predictions found in {args.pred_dir}")

    all_scores = {k: [] for k in classes.keys()}

    print(f"\nEvaluating {len(preds)} prediction(s) in {args.mode} mode...")
    print("=" * 60)

    for pth in preds:
        case = os.path.basename(pth)
        gt_path = os.path.join(args.gt_dir, case)
        
        if not os.path.exists(gt_path):
            print(f"⚠ GT missing for {case} - skipping")
            continue

        # Load images
        pred_img = sitk.ReadImage(pth)
        gt_img = sitk.ReadImage(gt_path)
        pred = sitk.GetArrayFromImage(pred_img).astype(np.int32)
        gt = sitk.GetArrayFromImage(gt_img).astype(np.int32)

        # Squeeze singleton dimensions if needed
        if pred.ndim == 3 and pred.shape[0] == 1:
            pred = pred[0]
        if gt.ndim == 3 and gt.shape[0] == 1:
            gt = gt[0]

        print(f"\n{case}")
        for c, name in classes.items():
            # Create binary masks for this class
            pred_class = (pred == c).astype(np.float32)
            gt_class = (gt == c).astype(np.float32)
            
            # Compute Dice score
            dice_score = compute_dice_score(pred_class, gt_class)
            all_scores[c].append(dice_score)
            print(f"  Dice {name:10s} : {dice_score:.4f}")

    print("\n" + "=" * 60)
    print("MEAN DICE SCORES")
    print("=" * 60)
    for c, name in classes.items():
        arr = np.array(all_scores[c], dtype=float)
        mean = float(arr.mean()) if arr.size else 0.0
        std = float(arr.std()) if arr.size > 1 else 0.0
        print(f"{name:10s}: {mean:.4f} ± {std:.4f}  (n={len(arr)})")
    print("=" * 60)


if __name__ == "__main__":
    main()
