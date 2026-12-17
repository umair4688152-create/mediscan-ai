"""
Reference PyTorch DenseNet-121 + Grad-CAM Training Pipeline.

Use this script when PyTorch, TorchVision, and real curated/de-identified CXR
datasets (e.g., RSNA Pneumonia / CheXpert / NIH ChestX-ray14 with patient-level
splits) are available. In offline/CPU environments without PyTorch, the
standalone NumPy GAP-CNN + Scikit-Learn Radiomics pipeline (`train_models.py`)
runs end-to-end.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    from torchvision import models
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def build_densenet121_classifier(num_classes: int = 3, pretrained: bool = True):
    """Build transfer-learning DenseNet-121 backbone with documented classification head."""
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch/TorchVision not installed. Install optional dependencies from requirements.txt "
            "or run training/train_models.py for the local NumPy/Scikit-Learn pipeline."
        )
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.25),
        nn.Linear(in_features, num_classes),
    )
    return model


class PyTorchGradCAM:
    """Standard Grad-CAM hook wrapper targeting DenseNet-121 final dense block."""

    def __init__(self, model, target_layer=None):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available.")
        self.model = model
        self.target_layer = target_layer or model.features.denseblock4
        self.activations = None
        self.gradients = None
        self._fwd = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, out):
        self.activations = out.detach()

    def _save_gradient(self, _module, _grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor, class_idx: int):
        self.model.zero_grad()
        logits = self.model(input_tensor)
        score = logits[:, class_idx].sum()
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np, torch.softmax(logits, dim=1).detach().cpu().numpy()[0]

    def close(self):
        self._fwd.remove()
        self._bwd.remove()
