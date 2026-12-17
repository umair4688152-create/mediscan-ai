"""
Medical Image Quality Assessment Module.

Evaluates grayscale radiograph arrays for:
  - Minimum resolution and aspect ratio
  - Blur / sharpness via discrete Laplacian variance
  - Dynamic contrast (standard deviation & P98-P02 spread)
  - Exposure saturation / clipping
Flags low-quality images for human review instead of forcing a prediction.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from PIL import Image


def assess_image_quality(img_gray: np.ndarray, min_dim: int = 128) -> Dict:
    arr = np.asarray(img_gray, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    h, w = arr.shape[:2]

    flags: List[str] = []
    reject = False

    if h < min_dim or w < min_dim:
        flags.append(f"resolution_too_low ({w}x{h} < {min_dim}x{min_dim})")
        reject = True

    aspect = w / max(h, 1)
    if aspect < 0.45 or aspect > 2.2:
        flags.append(f"unusual_aspect_ratio ({aspect:.2f})")
        reject = True

    # Resize a normalized copy to 256x256 for scale-consistent sharpness/contrast metrics
    pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").resize(
        (256, 256), Image.Resampling.BILINEAR
    )
    a256 = np.asarray(pil, dtype=np.float32)

    std_val = float(np.std(a256))
    p02, p98 = np.percentile(a256, [2.0, 98.0])
    dyn_range = float(p98 - p02)

    # Discrete Laplacian variance (blur metric)
    lap = (
        -4.0 * a256[1:-1, 1:-1]
        + a256[:-2, 1:-1]
        + a256[2:, 1:-1]
        + a256[1:-1, :-2]
        + a256[1:-1, 2:]
    )
    lap_var = float(np.var(lap))

    # Saturation / clipping
    clipped_frac = float(np.mean((a256 <= 2.0) | (a256 >= 253.0)))

    if std_val < 12.0 or dyn_range < 35.0:
        flags.append(f"poor_contrast (std={std_val:.1f}, range={dyn_range:.1f})")
        reject = True
    elif std_val < 20.0 or dyn_range < 65.0:
        flags.append(f"low_contrast_warning (std={std_val:.1f})")

    if lap_var < 8.0:
        flags.append(f"severe_blur_or_flat_signal (lap_var={lap_var:.1f})")
        reject = True
    elif lap_var < 18.0:
        flags.append(f"mild_blur_warning (lap_var={lap_var:.1f})")

    if clipped_frac > 0.50:
        flags.append(f"excessive_saturation_clipping ({clipped_frac * 100:.1f}%)")
        reject = True
    elif clipped_frac > 0.30:
        flags.append(f"moderate_clipping_warning ({clipped_frac * 100:.1f}%)")

    # Composite quality score [0..1]
    c_score = min(1.0, dyn_range / 140.0)
    b_score = min(1.0, lap_var / 60.0)
    s_score = max(0.0, 1.0 - clipped_frac * 1.5)
    quality_score = round(float(0.4 * c_score + 0.4 * b_score + 0.2 * s_score), 3)

    if reject:
        status = "reject"
    elif flags:
        status = "warn"
    else:
        status = "pass"

    return {
        "quality_status": status,
        "quality_score": quality_score,
        "flags": flags,
        "metrics": {
            "width": int(w),
            "height": int(h),
            "contrast_std": round(std_val, 2),
            "dynamic_range_p98_p02": round(dyn_range, 2),
            "laplacian_variance": round(lap_var, 2),
            "clipped_fraction": round(clipped_frac, 4),
        },
    }
