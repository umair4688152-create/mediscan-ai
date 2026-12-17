# MediScan AI – Dataset Documentation, Splitting Policy & Limitations

## 1. Purpose & Scope

This document describes the synthetic chest X-ray research dataset used by the local MediScan AI training pipeline (`training/synthetic_cxr_dataset.py` and `training/train_models.py`).

> **Critical Disclaimer**: Because real clinical DICOM/CXR datasets (e.g., NIH ChestX-ray14, CheXpert, RSNA Pneumonia Detection) require institutional data-use agreements and external regulatory governance, the local repository ships with a **deterministic, anatomically structured synthetic research dataset** (`128x128` grayscale radiographs). Models trained on this dataset operate strictly in **Research / Synthetic-Trained Demo Mode** and **MUST NOT** be used for real patient diagnosis or clinical triage.

---

## 2. Class Definitions (Supported Patterns Only)

The models are trained exclusively on three supported chest radiograph pattern classes:

1. **`normal`**: Clear bilateral lung fields, intact costophrenic angles, symmetric rib arcs, normal cardiothoracic ratio silhouette, and subtle normal bronchovascular markings.
2. **`pneumonia_pattern`**: Focal unilateral alveolar-like consolidation patch (left or right mid/lower lung zone) with soft-margin opacity and subtle air-bronchogram texture.
3. **`lung_opacity_pattern`**: Diffuse or patchy bilateral interstitial/ground-glass-like haze increasing mid-to-upper or bilateral lung field attenuation.

Models do **not** claim to detect pneumothorax, pleural effusion, tuberculosis, nodules, fractures, cardiomegaly, or any condition outside these three research patterns.

---

## 3. Data Cleaning, Label Verification & Patient-Level Splitting

- **Patient-Level Isolation**: Each synthetic patient (`SYN-PAT-0001` .. `SYN-PAT-0180`) has 2–3 longitudinal/repeat views with patient-specific anatomical variations (rib spacing, cardiac width, exposure, slight rotation).
- **Zero Data Leakage Split**: Splitting is performed strictly by `patient_id` (70% Train / 15% Validation / 15% Test). All images from any given patient belong exclusively to one split, preventing the model from memorizing patient-specific anatomy across train and test sets.
- **Label Verification**: Generator verifies finite pixel bounds (`0..255`), non-degenerate contrast (`std > 12.0`), minimum resolution (`128x128`), and records SHA-256 checksums to detect duplicate or corrupted samples.

---

## 4. Known Dataset Limitations, Class Imbalance & Bias Risks

1. **Synthetic Domain Gap**: Synthetic radiographs lack the full anatomical, pathological, and acquisition device heterogeneity of clinical hospital PACS archives (portable AP vs. PA views, medical lines/tubes, implants, comorbidities).
2. **Class Imbalance**: The generator intentionally introduces realistic mild imbalance (~40% `normal`, ~32% `pneumonia_pattern`, ~28% `lung_opacity_pattern`) and evaluates macro-averaged metrics alongside per-class sensitivity and specificity so majority-class accuracy does not mask minority-class performance.
3. **Shortcut Learning Risk**: In real CXR datasets, models frequently overfit to hospital markers, laterality annotations, or exposure differences. Our preprocessing normalizes intensity percentiles, and Grad-CAM / occlusion maps must always be inspected by a radiologist to verify attention falls within lung fields.
4. **Path Toward Clinical Validation**: Before any clinical deployment, models must undergo:
   - Retraining/fine-tuning on multi-center, expert-adjudicated real radiographs.
   - External validation on held-out institutions and subgroup fairness audits (age, sex, view position, scanner vendor).
   - Prospective reader-study evaluation and applicable medical-device regulatory clearance (e.g., FDA 510(k) / CE-MDR).
