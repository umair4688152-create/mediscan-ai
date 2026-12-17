"""
Deterministic Synthetic Chest X-Ray Research Dataset Generator.

Generates anatomically structured 128x128 grayscale chest radiographs grouped
strictly by patient_id so train/validation/test splits have zero patient leakage.
Clearly labeled for research/educational demonstration only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

CLASSES = ["normal", "pneumonia_pattern", "lung_opacity_pattern"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}


@dataclass
class SampleRecord:
    sample_id: str
    patient_id: str
    split: str
    label: str
    label_idx: int
    laterality: str
    exposure_shift: float
    sha256: str
    age_group: str
    sex: str


def _gaussian_2d(h: int, w: int, cy: float, cx: float, sy: float, sx: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return np.exp(-0.5 * (((yy - cy) / max(sy, 1e-3)) ** 2 + ((xx - cx) / max(sx, 1e-3)) ** 2))


def generate_synthetic_cxr(
    label: str,
    rng: np.random.Generator,
    size: int = 128,
    patient_anatomy: Dict[str, float] | None = None,
) -> Tuple[np.ndarray, Dict[str, str]]:
    """
    Create a 128x128 uint8 grayscale synthetic chest radiograph.
    Radiographic convention: denser tissue (bone/mediastinum/consolidation) is brighter;
    aerated lung fields are darker.
    """
    if label not in CLASS_TO_IDX:
        raise ValueError(f"Unsupported synthetic class: {label}")

    anatomy = patient_anatomy or {}
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ny = (yy / h) * 2.0 - 1.0  # [-1, 1]
    nx = (xx / w) * 2.0 - 1.0  # [-1, 1]

    shift_x = float(anatomy.get("shift_x", rng.uniform(-0.04, 0.04)))
    shift_y = float(anatomy.get("shift_y", rng.uniform(-0.04, 0.04)))
    rib_freq = float(anatomy.get("rib_freq", rng.uniform(16.0, 21.0)))
    cardiac_w = float(anatomy.get("cardiac_w", rng.uniform(0.18, 0.24)))
    exposure = float(rng.uniform(-0.07, 0.07))

    nx_s = nx - shift_x
    ny_s = ny - shift_y

    # Base soft-tissue chest wall silhouette (brighter outside thorax, darker aerated lungs)
    torso = np.exp(-((nx_s / 0.88) ** 2 + (ny_s / 0.95) ** 2))
    img = 0.22 + 0.34 * torso

    # Left and right lung masks (radiolucent = darker)
    left_lung = np.exp(-(((nx_s + 0.30) / 0.26) ** 2 + ((ny_s + 0.05) / 0.56) ** 2))
    right_lung = np.exp(-(((nx_s - 0.30) / 0.26) ** 2 + ((ny_s + 0.05) / 0.56) ** 2))
    lung_mask = np.clip(left_lung + right_lung, 0.0, 1.0)
    img -= 0.34 * lung_mask

    # Mediastinum, spine, and cardiac shadow (slightly shifted to anatomical left = viewer right)
    spine = np.exp(-((nx_s / 0.09) ** 2)) * 0.42
    heart = np.exp(-(((nx_s - 0.10) / cardiac_w) ** 2 + ((ny_s - 0.24) / 0.26) ** 2)) * 0.34
    diaphragm = (1.0 / (1.0 + np.exp(-14.0 * (ny_s - (0.48 - 0.16 * (nx_s ** 2)))))) * 0.36
    img += spine + heart + diaphragm

    # Posterior rib arcs across thorax
    rib_wave = 0.5 + 0.5 * np.cos(rib_freq * (ny_s + 0.14 * (nx_s ** 2)))
    rib_mask = np.exp(-((nx_s / 0.68) ** 2)) * np.exp(-((ny_s / 0.72) ** 2))
    img += 0.055 * rib_wave * rib_mask

    # Subtle perihilar vascular markings (present in all classes)
    hilar_l = _gaussian_2d(h, w, h * 0.47, w * 0.41, h * 0.09, w * 0.07)
    hilar_r = _gaussian_2d(h, w, h * 0.47, w * 0.59, h * 0.09, w * 0.07)
    img += 0.09 * (hilar_l + hilar_r)

    # Pathology patterns (strictly inside lung fields)
    laterality = "bilateral"
    if label == "pneumonia_pattern":
        side = rng.choice(["left", "right"])
        laterality = str(side)
        cx = w * (0.31 if side == "left" else 0.69) + rng.uniform(-5.0, 5.0)
        cy = h * rng.uniform(0.48, 0.66)
        sy = h * rng.uniform(0.09, 0.14)
        sx = w * rng.uniform(0.08, 0.12)
        consolidation = _gaussian_2d(h, w, cy, cx, sy, sx)
        # Air-bronchogram micro-streaks inside focal consolidation
        streaks = 0.85 + 0.15 * np.sin(0.55 * yy + 0.35 * xx)
        img += 0.36 * consolidation * streaks * np.clip(lung_mask + 0.25, 0.0, 1.0)

    elif label == "lung_opacity_pattern":
        laterality = "bilateral"
        # Diffuse patchy interstitial / ground-glass opacities across multiple zones
        n_patches = int(rng.integers(4, 7))
        opacity_map = np.zeros((h, w), dtype=np.float32)
        for p_idx in range(n_patches):
            side_sign = -1.0 if (p_idx % 2 == 0) else 1.0
            cx = w * (0.5 + side_sign * rng.uniform(0.14, 0.26))
            cy = h * rng.uniform(0.28, 0.64)
            opacity_map += _gaussian_2d(h, w, cy, cx, h * rng.uniform(0.08, 0.13), w * rng.uniform(0.08, 0.13))
        opacity_map = np.clip(opacity_map, 0.0, 1.35)
        img += 0.21 * opacity_map * np.clip(lung_mask + 0.20, 0.0, 1.0)

    # Acquisition quantum mottle / Gaussian noise + exposure offset
    noise = rng.normal(0.0, 0.022, size=(h, w)).astype(np.float32)
    img = img + noise + exposure
    img_u8 = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
    return img_u8, {"laterality": laterality, "exposure_shift": f"{exposure:.4f}"}


def build_patient_split_dataset(
    n_patients: int = 180,
    seed: int = 42,
    size: int = 128,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], List[SampleRecord]]:
    """
    Build patient-level split dataset (70% train, 15% val, 15% test) with zero patient overlap.
    Returns:
      splits: {'train': (X, y), 'val': (X, y), 'test': (X, y)}
      records: list of SampleRecord metadata
    """
    rng = np.random.default_rng(seed)
    patient_indices = np.arange(n_patients)
    rng.shuffle(patient_indices)

    n_train = int(0.70 * n_patients)
    n_val = int(0.15 * n_patients)
    split_map: Dict[int, str] = {}
    for i, pid in enumerate(patient_indices):
        if i < n_train:
            split_map[int(pid)] = "train"
        elif i < n_train + n_val:
            split_map[int(pid)] = "val"
        else:
            split_map[int(pid)] = "test"

    # Realistic mild class imbalance: 40% normal, 32% pneumonia_pattern, 28% lung_opacity_pattern
    class_probs = [0.40, 0.32, 0.28]
    age_groups = ["18-34", "35-49", "50-64", "65+"]
    sexes = ["M", "F"]

    buckets: Dict[str, List[Tuple[np.ndarray, int]]] = {"train": [], "val": [], "test": []}
    records: List[SampleRecord] = []
    seen_hashes = set()

    for pid in range(n_patients):
        split = split_map[pid]
        patient_code = f"SYN-PAT-{pid + 1:04d}"
        anatomy = {
            "shift_x": float(rng.uniform(-0.04, 0.04)),
            "shift_y": float(rng.uniform(-0.04, 0.04)),
            "rib_freq": float(rng.uniform(16.0, 21.0)),
            "cardiac_w": float(rng.uniform(0.18, 0.24)),
        }
        age_group = str(rng.choice(age_groups))
        sex = str(rng.choice(sexes))
        n_views = int(rng.integers(2, 4))  # 2-3 images per patient
        base_label = str(rng.choice(CLASSES, p=class_probs))

        for v in range(n_views):
            # Same patient may have normal follow-up or primary condition
            label = base_label if v == 0 or rng.random() < 0.8 else "normal"
            img_u8, info = generate_synthetic_cxr(label, rng, size=size, patient_anatomy=anatomy)

            # Data cleaning & label verification gate
            if img_u8.shape != (size, size) or float(np.std(img_u8)) < 12.0:
                continue
            digest = hashlib.sha256(img_u8.tobytes()).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            label_idx = CLASS_TO_IDX[label]
            buckets[split].append((img_u8, label_idx))
            records.append(
                SampleRecord(
                    sample_id=f"{patient_code}-V{v + 1}",
                    patient_id=patient_code,
                    split=split,
                    label=label,
                    label_idx=label_idx,
                    laterality=info["laterality"],
                    exposure_shift=float(info["exposure_shift"]),
                    sha256=digest,
                    age_group=age_group,
                    sex=sex,
                )
            )

    splits: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for split_name, items in buckets.items():
        X = np.stack([it[0] for it in items], axis=0)
        y = np.array([it[1] for it in items], dtype=np.int64)
        splits[split_name] = (X, y)

    return splits, records


def save_dataset_manifest(records: List[SampleRecord], out_path: Path) -> None:
    by_split: Dict[str, Dict[str, int]] = {}
    patients_by_split: Dict[str, set] = {}
    for r in records:
        by_split.setdefault(r.split, {c: 0 for c in CLASSES})
        by_split[r.split][r.label] += 1
        patients_by_split.setdefault(r.split, set()).add(r.patient_id)

    # Verify zero patient overlap
    s_train = patients_by_split.get("train", set())
    s_val = patients_by_split.get("val", set())
    s_test = patients_by_split.get("test", set())
    overlap = len((s_train & s_val) | (s_train & s_test) | (s_val & s_test))

    manifest = {
        "dataset_name": "MediScan Synthetic Chest X-Ray Research Dataset",
        "is_synthetic": True,
        "clinical_validation_status": "not_clinically_validated_research_only",
        "classes": CLASSES,
        "total_samples": len(records),
        "patient_counts_by_split": {k: len(v) for k, v in patients_by_split.items()},
        "patient_overlap_count": overlap,
        "class_counts_by_split": by_split,
        "samples": [asdict(r) for r in records[:30]],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
