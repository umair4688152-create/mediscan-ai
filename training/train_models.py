"""
Offline AI Model Training & Patient-Level Evaluation Pipeline.

Trains two independent chest X-ray research models on strict patient-level
train/validation/test splits:
  1) mediscan-cxr-gapcnn-v1    (SpatialGAPCNN + Grad-CAM explainability)
  2) mediscan-cxr-radiomics-v1 (Radiomics + MLPClassifier + Occlusion Sensitivity)

Computes genuine held-out test metrics (Accuracy, Macro Precision, Recall, F1,
Sensitivity, Specificity, One-vs-Rest AUROC, Confusion Matrix, and ROC Curves)
and saves versioned artifacts to `model_registry/`.
"""

from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from ai_service.model_core import (
    CLASSES,
    SpatialGAPCNN,
    extract_radiomics_features,
    preprocess_image_array,
)
from training.synthetic_cxr_dataset import (
    build_patient_split_dataset,
    save_dataset_manifest,
)


def compute_full_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: List[str]) -> Dict:
    y_pred = np.argmax(probs, axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    per_class = {}
    sens_list = []
    spec_list = []
    roc_curves = {}
    auroc_list = []

    for idx, cname in enumerate(class_names):
        tp = int(cm[idx, idx])
        fn = int(cm[idx, :].sum() - tp)
        fp = int(cm[:, idx].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        sens_list.append(sens)
        spec_list.append(spec)

        y_bin = (y_true == idx).astype(np.int32)
        fpr, tpr, _ = roc_curve(y_bin, probs[:, idx])
        auc_val = float(roc_auc_score(y_bin, probs[:, idx]))
        auroc_list.append(auc_val)

        # Downsample ROC points cleanly for JSON chart rendering
        step = max(1, len(fpr) // 25)
        roc_curves[cname] = {
            "auroc": round(auc_val, 4),
            "points": [
                {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
                for f, t in zip(fpr[::step], tpr[::step])
            ]
            + [{"fpr": 1.0, "tpr": 1.0}],
        }
        per_class[cname] = {
            "sensitivity": round(float(sens), 4),
            "specificity": round(float(spec), 4),
            "precision": round(float(tp / max(tp + fp, 1)), 4),
            "support": int(tp + fn),
        }

    return {
        "evaluation_split": "held_out_patient_test",
        "sample_count": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "sensitivity_macro": round(float(np.mean(sens_list)), 4),
        "specificity_macro": round(float(np.mean(spec_list)), 4),
        "auroc_macro": round(float(np.mean(auroc_list)), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "roc_curves": roc_curves,
    }


def preprocess_split(X_u8: np.ndarray) -> np.ndarray:
    return np.stack([preprocess_image_array(img) for img in X_u8], axis=0)


def train_gap_cnn(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> SpatialGAPCNN:
    model = SpatialGAPCNN(seed=42, n_classes=len(CLASSES))
    counts = np.bincount(y_train, minlength=len(CLASSES)).astype(np.float32)
    class_weights = (counts.sum() / (len(CLASSES) * np.maximum(counts, 1.0))).astype(np.float32)

    opt_state = {"t": 0, "m": {}, "v": {}}
    rng = np.random.default_rng(42)
    batch_size = 32
    best_val_acc = -1.0
    best_weights = None

    for epoch in range(1, 25):
        perm = rng.permutation(len(X_train))
        epoch_losses = []
        for start in range(0, len(X_train), batch_size):
            idx = perm[start : start + batch_size]
            _, cache = model.forward(X_train[idx])
            loss = model.backward_step(cache, y_train[idx], class_weights, opt_state, lr=0.008)
            epoch_losses.append(loss)

        val_probs, _ = model.forward(X_val)
        val_acc = float(accuracy_score(y_val, np.argmax(val_probs, axis=1)))
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_weights = (
                model.w1.copy(),
                model.b1.copy(),
                model.w2.copy(),
                model.b2.copy(),
                model.w_cls.copy(),
                model.b_cls.copy(),
            )
        if epoch % 6 == 0 or epoch == 24:
            print(f"[GAP-CNN] Epoch {epoch:02d}/24 | loss={np.mean(epoch_losses):.4f} | val_acc={val_acc:.4f}")

    if best_weights is not None:
        model.w1, model.b1, model.w2, model.b2, model.w_cls, model.b_cls = best_weights

    # Fit training embedding statistics for OOD detection
    _, train_cache = model.forward(X_train)
    gaps = train_cache["gap"]
    model.feat_mean = gaps.mean(axis=0).astype(np.float32)
    model.feat_std = np.maximum(gaps.std(axis=0), 0.05).astype(np.float32)
    return model


def train_radiomics_mlp(X_train: np.ndarray, y_train: np.ndarray) -> Dict:
    f_train = extract_radiomics_features(X_train)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    alpha=0.02,
                    max_iter=400,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=42,
                ),
            ),
        ]
    )
    pipe.fit(f_train, y_train)
    scaled_train = pipe.named_steps["scaler"].transform(f_train)
    return {
        "pipeline": pipe,
        "feat_mean": scaled_train.mean(axis=0).astype(np.float32),
        "feat_std": np.maximum(scaled_train.std(axis=0), 0.1).astype(np.float32),
    }


def main() -> None:
    print("Building patient-level split synthetic CXR research dataset...")
    splits, records = build_patient_split_dataset(n_patients=180, seed=42, size=128)
    save_dataset_manifest(records, ROOT_DIR / "training" / "dataset_manifest.json")

    X_tr = preprocess_split(splits["train"][0])
    y_tr = splits["train"][1]
    X_va = preprocess_split(splits["val"][0])
    y_va = splits["val"][1]
    X_te = preprocess_split(splits["test"][0])
    y_te = splits["test"][1]
    print(f"Split sizes -> train={len(y_tr)}, val={len(y_va)}, test={len(y_te)} (zero patient overlap)")

    registry_root = ROOT_DIR / "model_registry"
    now_iso = datetime.now(timezone.utc).isoformat()

    # 1. Train & Evaluate SpatialGAPCNN
    print("\nTraining Model 1: mediscan-cxr-gapcnn-v1 (Spatial GAP-CNN + Grad-CAM)...")
    cnn = train_gap_cnn(X_tr, y_tr, X_va, y_va)
    cnn_test_probs, _ = cnn.forward(X_te)
    cnn_metrics = compute_full_metrics(y_te, cnn_test_probs, CLASSES)
    print(f"[GAP-CNN] Test Acc={cnn_metrics['accuracy']} | F1={cnn_metrics['f1_macro']} | AUROC={cnn_metrics['auroc_macro']}")

    cnn_dir = registry_root / "mediscan-cxr-gapcnn" / "1.0.0"
    cnn_dir.mkdir(parents=True, exist_ok=True)
    cnn_weights_path = cnn_dir / "weights.npz"
    cnn.save_npz(str(cnn_weights_path))
    cnn_card = {
        "model_key": "mediscan-cxr-gapcnn",
        "version": "1.0.0",
        "display_name": "MediScan CXR GAP-CNN v1.0 (Research Demo)",
        "architecture": "2-Layer Spatial ConvNet + Global Average Pooling + Softmax (Grad-CAM)",
        "task_scope": "Chest X-ray pattern research: normal, pneumonia_pattern, lung_opacity_pattern",
        "validation_status": "research_demo_only",
        "supported_classes": CLASSES,
        "preprocessing": "128x128 grayscale, 1-99 percentile clip, per-image z-score normalization",
        "explainability_method": "Grad-CAM (GAP spatial activation weighting)",
        "limitations": (
            "Trained on synthetic chest radiograph research data only. NOT clinically validated. "
            "Cannot detect pneumothorax, effusion, nodules, or non-chest anatomy. "
            "Requires independent multi-center clinical validation before diagnostic use."
        ),
        "trained_at": now_iso,
        "artifact_file": "weights.npz",
        "eval_metrics": cnn_metrics,
    }
    (cnn_dir / "model_card.json").write_text(json.dumps(cnn_card, indent=2), encoding="utf-8")

    # 2. Train & Evaluate Radiomics MLP
    print("\nTraining Model 2: mediscan-cxr-radiomics-v1 (Spatial Radiomics + MLP)...")
    rad_bundle = train_radiomics_mlp(X_tr, y_tr)
    f_te = extract_radiomics_features(X_te)
    rad_test_probs = rad_bundle["pipeline"].predict_proba(f_te)
    rad_metrics = compute_full_metrics(y_te, rad_test_probs, CLASSES)
    print(f"[Radiomics-MLP] Test Acc={rad_metrics['accuracy']} | F1={rad_metrics['f1_macro']} | AUROC={rad_metrics['auroc_macro']}")

    rad_dir = registry_root / "mediscan-cxr-radiomics" / "1.0.0"
    rad_dir.mkdir(parents=True, exist_ok=True)
    rad_weights_path = rad_dir / "model.pkl"
    with open(rad_weights_path, "wb") as fh:
        pickle.dump(rad_bundle, fh)
    rad_card = {
        "model_key": "mediscan-cxr-radiomics",
        "version": "1.0.0",
        "display_name": "MediScan CXR Radiomics-MLP v1.0 (Research Demo)",
        "architecture": "44-Feature Zonal Radiomics + StandardScaler + 2-Layer MLP (Occlusion Sensitivity)",
        "task_scope": "Chest X-ray texture/zonal pattern research: normal, pneumonia_pattern, lung_opacity_pattern",
        "validation_status": "research_demo_only",
        "supported_classes": CLASSES,
        "preprocessing": "128x128 grayscale, 1-99 percentile clip, per-image z-score normalization",
        "explainability_method": "Spatial Occlusion Sensitivity Map (8x8 grid perturbation)",
        "limitations": (
            "Hand-crafted zonal radiomics features trained on synthetic research radiographs only. "
            "Sensitive to gross positioning shifts and NOT clinically validated for patient care."
        ),
        "trained_at": now_iso,
        "artifact_file": "model.pkl",
        "eval_metrics": rad_metrics,
    }
    (rad_dir / "model_card.json").write_text(json.dumps(rad_card, indent=2), encoding="utf-8")
    print("\nTraining complete. Versioned artifacts saved to model_registry/.")


if __name__ == "__main__":
    main()
