"""
Guardrailed Healthcare Information AI Assistant.

Explains model capabilities, confidence scores, Grad-CAM visualizations,
limitations, and radiologist interpretation best practices.
Strictly refuses autonomous patient diagnosis or treatment recommendations.
"""

from __future__ import annotations

from typing import Dict, Optional


TREATMENT_OR_DIAGNOSIS_TRIGGERS = (
    "prescribe",
    "medication",
    "antibiotic",
    "dosage",
    "dose",
    "treat ",
    "treatment plan",
    "what medicine",
    "cure",
    "diagnose this patient",
    "does this patient have",
    "should we discharge",
    "surgery",
)


def answer_healthcare_info_query(
    question: str,
    *,
    model_card: Optional[Dict] = None,
    prediction: Optional[Dict] = None,
) -> Dict:
    q = (question or "").strip()
    q_low = q.lower()
    if not q:
        return {
            "answer": "Ask a question about model scope, confidence scores, Grad-CAM heatmaps, or known AI limitations.",
            "guardrail_triggered": False,
        }

    if any(trigger in q_low for trigger in TREATMENT_OR_DIAGNOSIS_TRIGGERS):
        return {
            "guardrail_triggered": True,
            "answer": (
                "Clinical Safety Guardrail: MediScan AI cannot diagnose patients, confirm disease, "
                "or recommend medications or treatment plans. This platform provides preliminary "
                "decision-support research outputs only. All clinical diagnoses and treatment decisions "
                "must be made by a qualified radiologist and treating physician using full clinical context."
            ),
        }

    parts = []
    if "grad-cam" in q_low or "heatmap" in q_low or "explain" in q_low or "attention" in q_low:
        parts.append(
            "What Grad-CAM / Attention Heatmaps Represent: Grad-CAM weights the final spatial convolutional "
            "feature maps by their influence on the predicted class score. Warm colors (red/yellow) show "
            "regions that increased the model's mathematical score for that pattern. Attention is NOT proof "
            "of disease—models can attend to rib edges, medical devices, or exposure artifacts, so a radiologist "
            "must always inspect the original radiograph."
        )

    if "confidence" in q_low or "score" in q_low or "uncertain" in q_low or "inconclusive" in q_low:
        parts.append(
            "What Confidence Scores Mean: The confidence score (0%–100%) is the model's softmax probability "
            "across its trained classes only—it is NOT the true clinical probability of disease. Predictions below "
            "60% confidence or with elevated Out-of-Distribution (OOD) distance are flagged as 'Inconclusive' for mandatory human review."
        )

    if "limit" in q_low or "bias" in q_low or "validat" in q_low or "model" in q_low or not parts:
        if model_card:
            parts.append(
                f"Selected Model ({model_card.get('display_name')} v{model_card.get('version')}): "
                f"Scope: {model_card.get('task_scope')}. Validation status: {model_card.get('validation_status')}. "
                f"Known limitations: {model_card.get('limitations_text') or model_card.get('limitations')}"
            )
        else:
            parts.append(
                "Model Scope & Limitations: MediScan AI currently evaluates three research chest X-ray patterns "
                "(normal, pneumonia_pattern, lung_opacity_pattern) in Research Demo Mode. It does not detect "
                "pneumothorax, nodules, effusion, or non-thoracic pathology, and is not clinically validated."
            )

    if prediction:
        parts.append(
            f"Current Analysis Context (Decision-Support Only): Pattern '{prediction['predicted_class']}' "
            f"at {prediction['confidence_score'] * 100:.1f}% confidence (status: {prediction['status']}). "
            "Radiologists should verify lung field clarity, costophrenic angles, and clinical history before signing off."
        )

    return {
        "guardrail_triggered": False,
        "answer": "\n\n".join(parts),
    }
