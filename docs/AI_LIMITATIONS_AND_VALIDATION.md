# AI Limitations, Bias Risks, and Clinical Validation Roadmap

## 1. Intended Use & Hard Boundaries

MediScan AI is a **clinical decision-support and educational research platform**. It is **NOT** a Software as a Medical Device (SaMD), **NOT** FDA-cleared or CE-marked, and **MUST NOT** be used for autonomous patient triage, diagnosis, or treatment selection.

- AI outputs never automatically become confirmed findings.
- Only qualified radiologists can sign off clinical observations and finalize reports.
- The Healthcare Information AI Assistant refuses diagnostic and treatment questions by design.

## 2. Current Model Scope & Research/Demo Mode

The local models (`mediscan-cxr-gapcnn` v1.0.0 and `mediscan-cxr-radiomics` v1.0.0) are trained exclusively on a **synthetic, patient-level split chest X-ray research dataset** (`training/synthetic_cxr_dataset.py`) covering three research patterns:
- `normal`
- `pneumonia_pattern`
- `lung_opacity_pattern`

They **cannot** detect pneumothorax, pleural effusion, pulmonary nodules/masses, tuberculosis, cardiomegaly, rib fractures, or misplaced lines/tubes.

## 3. Uncertainty, Quality Gates & Out-of-Distribution (OOD) Handling

1. **Image Quality Rejection (`ai_service/quality.py`)**: Images failing minimum resolution (`128x128`), contrast spread, saturation clipping, or Laplacian sharpness thresholds are rejected as `quality_rejected` and flagged for human review rather than forcing a prediction.
2. **Low-Confidence & OOD Detection**: Predictions with top-1 probability `< 0.60` OR standardized embedding distance `> 3.20` from the training manifold are automatically marked `uncertainty_flag = True` and `status = "inconclusive"`.
3. **Explainability Caveats**: Grad-CAM and Spatial Occlusion maps visualize mathematical sensitivity of the model's feature maps. High attention does **not** prove pathology and can reflect anatomical edges or image artifacts.

## 4. Path Toward Clinical Validation

1. Replace synthetic training data with IRB-approved, multi-institutional, radiologist-adjudicated DICOM datasets (using `training/torch_densenet_reference.py`).
2. Enforce strict patient-level and institution-level external test splits.
3. Audit calibration curves (Brier score, ECE) and subgroup fairness across age, sex, race, view position (AP vs. PA), and X-ray hardware vendors.
4. Conduct prospective multi-reader clinical utility studies and obtain regulatory clearance prior to clinical deployment.
