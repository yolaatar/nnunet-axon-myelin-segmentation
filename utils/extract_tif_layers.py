"""TIFF Layer Extraction

Extracts the first N layers from multi-layer TIFF stacks.
Supports both standard multi-page TIFFs and OME-TIFF formats.
"""

import argparse
from pathlib import Path
import numpy as np

try:
    import tifffile as tiff
except ImportError:
    raise SystemExit("Please install tifffile first: pip install tifffile")

def extract_first_layers(in_path: Path, out_path: Path, num_layers: int = 5):
    """Extract first N layers from a TIFF stack, preserving metadata."""
    in_path = Path(in_path)
    out_path = Path(out_path)
    if num_layers <= 0:
        raise ValueError("num_layers must be >= 1")

    with tiff.TiffFile(in_path) as tf:
        # For multi-page TIFFs, read pages directly (faster than loading entire series)
        if len(tf.pages) > 1:
            k = min(num_layers, len(tf.pages))
            # Read first k pages lazily
            layers = [tf.pages[i].asarray() for i in range(k)]
            stack = np.stack(layers, axis=0)  # (k, H, W) or (k, H, W, C)
            # Preserve ImageJ metadata if present
            imagej = getattr(tf, "is_imagej", False)
            ij_meta = getattr(tf, "imagej_metadata", None)
            meta = {}
            if ij_meta:
                meta.update(ij_meta)
            # Preserve axis information from OME metadata if available
            if tf.series:
                axes = tf.series[0].axes
                # Set axes based on stack dimensions: (Z, Y, X) or (Z, Y, X, C)
                if stack.ndim == 3:
                    meta.setdefault("axes", "ZYX")
                elif stack.ndim == 4:
                    # assume last dim is channels
                    meta.setdefault("axes", "ZYXC")
            tiff.imwrite(out_path, stack, imagej=imagej, metadata=meta)
            return

        # For single-series TIFFs (like OME-TIFF), slice along Z axis if present
        s = tf.series[0]
        axes = s.axes  # Format like 'ZYX', 'TCZYX', etc.
        arr = s.asarray()  # Note: loads entire array; use chunked I/O for very large files
        if "Z" in axes:
            z_axis = axes.index("Z")
            k = min(num_layers, arr.shape[z_axis])
            sl = [slice(None)] * arr.ndim
            sl[z_axis] = slice(0, k)
            stack = arr[tuple(sl)]
        else:
            # No Z dimension found - treat as single-plane image
            stack = np.expand_dims(arr, axis=0)

        # Preserve axis information in output
        meta = {"axes": axes}
        tiff.imwrite(out_path, stack, metadata=meta)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Extract first N layers from a TIFF")
    p.add_argument("input_tif", type=Path, help="Path to input .tif/.tiff")
    p.add_argument("output_tif", type=Path, help="Path to output .tif/.tiff")
    p.add_argument("--layers", "-n", type=int, default=5, help="Number of first layers to extract (default: 5)")
    args = p.parse_args()
    extract_first_layers(args.input_tif, args.output_tif, args.layers)
    print(f"Saved first {args.layers} layer(s) to: {args.output_tif}")
