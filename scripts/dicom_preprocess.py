"""DICOM (.dcm) to 8-bit RGB PNG preprocessing with clinical Hounsfield Unit (HU) windowing."""

import argparse
import glob
import os
from typing import Optional, Tuple

import numpy as np
import pydicom
from PIL import Image

# Standard clinical CT window presets: (WindowCenter, WindowWidth)
WINDOW_PRESETS = {
    "lung": (-600.0, 1500.0),
    "mediastinum": (40.0, 400.0),
    "brain": (40.0, 80.0),
    "subdural": (75.0, 215.0),
    "bone": (300.0, 1500.0),
}


def _first_float(val) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (list, tuple)) or hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
        val = list(val)[0]
    return float(val)


def dicom_to_pil(dcm_path: str, preset: str = "auto") -> Image.Image:
    """Load a DICOM file, apply HU rescale + windowing, and return an 8-bit RGB PIL Image."""
    ds = pydicom.dcmread(dcm_path)
    arr = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + intercept

    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr

    wc, ww = None, None
    if preset != "auto":
        if preset not in WINDOW_PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from: auto, {', '.join(WINDOW_PRESETS)}")
        wc, ww = WINDOW_PRESETS[preset]
    else:
        wc = _first_float(getattr(ds, "WindowCenter", None))
        ww = _first_float(getattr(ds, "WindowWidth", None))

    if wc is not None and ww is not None and ww > 0:
        low = wc - ww / 2.0
        high = wc + ww / 2.0
        arr = np.clip(arr, low, high)
    else:
        low, high = np.percentile(arr, [0.5, 99.5])
        if high > low:
            arr = np.clip(arr, low, high)

    denom = float(arr.max() - arr.min())
    if denom > 0:
        arr = (arr - arr.min()) / denom * 255.0
    else:
        arr = np.zeros_like(arr)

    img_u8 = arr.astype(np.uint8)
    if img_u8.ndim == 2:
        return Image.fromarray(img_u8, mode="L").convert("RGB")
    if img_u8.ndim == 3 and img_u8.shape[-1] == 3:
        return Image.fromarray(img_u8, mode="RGB")
    return Image.fromarray(img_u8[..., 0], mode="L").convert("RGB")


def main():
    parser = argparse.ArgumentParser(description="Convert DICOM (.dcm) files to windowed RGB PNGs.")
    parser.add_argument("--input", required=True, help="Input .dcm file or directory containing .dcm files")
    parser.add_argument("--output", required=True, help="Output .png file or directory")
    parser.add_argument(
        "--preset",
        default="auto",
        choices=["auto", *WINDOW_PRESETS.keys()],
        help="Clinical HU window preset (default: auto from DICOM tags)",
    )
    args = parser.parse_args()

    if os.path.isfile(args.input):
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        dicom_to_pil(args.input, preset=args.preset).save(args.output)
        print(f"Saved: {args.output} (preset={args.preset})")
        return

    os.makedirs(args.output, exist_ok=True)
    dcm_files = sorted(glob.glob(os.path.join(args.input, "**", "*.dcm"), recursive=True))
    if not dcm_files:
        raise FileNotFoundError(f"No .dcm files found under {args.input}")

    for path in dcm_files:
        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.output, f"{stem}.png")
        dicom_to_pil(path, preset=args.preset).save(out_path)
    print(f"Converted {len(dcm_files)} DICOM files to {args.output} (preset={args.preset})")


if __name__ == "__main__":
    main()
