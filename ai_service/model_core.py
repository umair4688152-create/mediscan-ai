"""
Shared Preprocessing, CNN Architecture, Radiomics Extractor, and Explainability Core.

Used identically by both the offline training pipeline (`training/train_models.py`)
and the standalone AI inference microservice (`ai_service/server.py`) to guarantee
zero training-serving skew.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

CLASSES = ["normal", "pneumonia_pattern", "lung_opacity_pattern"]
TARGET_SIZE = 128


def preprocess_image_array(img_gray_2d: np.ndarray, size: int = TARGET_SIZE) -> np.ndarray:
    """
    Exact documented preprocessing pipeline:
      1. Convert 2D grayscale array to uint8/float and resize bilinearly to 128x128.
      2. Clip extreme intensity outliers at 1st and 99th percentiles.
      3. Standardize per-image to zero mean and unit variance (mitigates exposure bias).
    Returns float32 array of shape (1, size, size).
    """
    arr = np.asarray(img_gray_2d, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    lo, hi = np.percentile(arr, [1.0, 99.0])
    if hi - lo > 1e-5:
        arr = np.clip(arr, lo, hi)
        arr = (arr - lo) / (hi - lo) * 255.0
    pil_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    if pil_img.size != (size, size):
        pil_img = pil_img.resize((size, size), Image.Resampling.BILINEAR)
    x = np.asarray(pil_img, dtype=np.float32) / 255.0
    mean = float(np.mean(x))
    std = float(np.std(x)) + 1e-5
    x_norm = (x - mean) / std
    return x_norm[np.newaxis, :, :]


def _conv2d_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized 2D convolution forward using im2col (sliding_window_view)."""
    bsz, c_in, h, _w_in = x.shape
    c_out, _, kh, kw = w.shape
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    # windows shape: (B, C_in, H_out, W_out, kh, kw)
    windows = sliding_window_view(x_pad, (kh, kw), axis=(2, 3))
    h_out, w_out = windows.shape[2], windows.shape[3]
    # cols: (B, H_out, W_out, C_in * kh * kw)
    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(bsz * h_out * w_out, c_in * kh * kw)
    w_mat = w.reshape(c_out, c_in * kh * kw).T
    out = cols @ w_mat + b[np.newaxis, :]
    out = out.reshape(bsz, h_out, w_out, c_out).transpose(0, 3, 1, 2)
    return out, cols


def _conv2d_backward(
    dout: np.ndarray,
    cols: np.ndarray,
    w: np.ndarray,
    x_shape: Tuple[int, int, int, int],
    pad: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact gradient wrt inputs, weights, and bias for 2D convolution."""
    bsz, c_in, h, w_in = x_shape
    c_out, _, kh, kw = w.shape
    h_out, w_out = dout.shape[2], dout.shape[3]
    dout_flat = dout.transpose(0, 2, 3, 1).reshape(bsz * h_out * w_out, c_out)

    db = dout_flat.sum(axis=0)
    dw_flat = dout_flat.T @ cols
    dw = dw_flat.reshape(c_out, c_in, kh, kw)

    w_mat = w.reshape(c_out, c_in * kh * kw)
    dcols = dout_flat @ w_mat
    dcols = dcols.reshape(bsz, h_out, w_out, c_in, kh, kw).transpose(0, 3, 1, 2, 4, 5)

    dx_pad = np.zeros((bsz, c_in, h + 2 * pad, w_in + 2 * pad), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            dx_pad[:, :, i : i + h_out, j : j + w_out] += dcols[:, :, :, :, i, j]
    if pad > 0:
        dx = dx_pad[:, :, pad:-pad, pad:-pad]
    else:
        dx = dx_pad
    return dx, dw, db


def _avgpool_forward(x: np.ndarray, k: int) -> np.ndarray:
    bsz, ch, h, w = x.shape
    return x.reshape(bsz, ch, h // k, k, w // k, k).mean(axis=(3, 5))


def _avgpool_backward(dout: np.ndarray, k: int) -> np.ndarray:
    return np.repeat(np.repeat(dout, k, axis=2), k, axis=3) / float(k * k)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / (exp.sum(axis=1, keepdims=True) + 1e-12)


class SpatialGAPCNN:
    """
    2-Layer Convolutional Neural Network with Global Average Pooling (NumPy).
    Architecture:
      Input (1x128x128)
      -> Conv1 (8x5x5, pad=2) + ReLU + AvgPool(4x4) -> (8x32x32)
      -> Conv2 (16x3x3, pad=1) + ReLU + AvgPool(2x2) -> (16x16x16)  [CAM Target Layer]
      -> GlobalAveragePool -> (16,)
      -> Linear(16 -> 3) + Softmax
    """

    def __init__(self, seed: int = 42, n_classes: int = 3):
        rng = np.random.default_rng(seed)
        self.n_classes = n_classes
        # He initialization
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / (1 * 25)), size=(8, 1, 5, 5)).astype(np.float32)
        self.b1 = np.zeros(8, dtype=np.float32)
        self.w2 = rng.normal(0.0, np.sqrt(2.0 / (8 * 9)), size=(16, 8, 3, 3)).astype(np.float32)
        self.b2 = np.zeros(16, dtype=np.float32)
        self.w_cls = rng.normal(0.0, np.sqrt(2.0 / 16.0), size=(16, n_classes)).astype(np.float32)
        self.b_cls = np.zeros(n_classes, dtype=np.float32)
        # Training manifold statistics for OOD detection
        self.feat_mean = np.zeros(16, dtype=np.float32)
        self.feat_std = np.ones(16, dtype=np.float32)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        z1, cols1 = _conv2d_forward(x, self.w1, self.b1, pad=2)
        a1 = np.maximum(0.0, z1)
        p1 = _avgpool_forward(a1, 4)

        z2, cols2 = _conv2d_forward(p1, self.w2, self.b2, pad=1)
        a2 = np.maximum(0.0, z2)
        p2 = _avgpool_forward(a2, 2)  # (B, 16, 16, 16)

        gap = p2.mean(axis=(2, 3))  # (B, 16)
        logits = gap @ self.w_cls + self.b_cls[np.newaxis, :]
        probs = _softmax(logits)
        cache = {
            "x_shape": np.array(x.shape),
            "z1": z1,
            "cols1": cols1,
            "p1_shape": np.array(p1.shape),
            "z2": z2,
            "cols2": cols2,
            "p2": p2,
            "gap": gap,
            "probs": probs,
        }
        return probs, cache

    def backward_step(self, cache: Dict[str, np.ndarray], y_idx: np.ndarray, class_weights: np.ndarray, opt_state: Dict, lr: float = 0.008) -> float:
        probs = cache["probs"]
        bsz = probs.shape[0]
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(bsz), y_idx] = 1.0
        sample_w = class_weights[y_idx][:, np.newaxis]

        loss = -np.mean(sample_w * np.sum(one_hot * np.log(probs + 1e-9), axis=1, keepdims=True))
        dlogits = ((probs - one_hot) * sample_w) / float(bsz)

        gap = cache["gap"]
        dw_cls = gap.T @ dlogits + 1e-4 * self.w_cls
        db_cls = dlogits.sum(axis=0)
        dgap = dlogits @ self.w_cls.T

        p2 = cache["p2"]
        h2, w2 = p2.shape[2], p2.shape[3]
        dp2 = np.broadcast_to(dgap[:, :, np.newaxis, np.newaxis], p2.shape) / float(h2 * w2)

        da2 = _avgpool_backward(dp2, 2)
        dz2 = da2 * (cache["z2"] > 0.0)
        dp1, dw2, db2 = _conv2d_backward(dz2, cache["cols2"], self.w2, tuple(cache["p1_shape"]), pad=1)
        dw2 += 1e-4 * self.w2

        da1 = _avgpool_backward(dp1, 4)
        dz1 = da1 * (cache["z1"] > 0.0)
        _, dw1, db1 = _conv2d_backward(dz1, cache["cols1"], self.w1, tuple(cache["x_shape"]), pad=2)
        dw1 += 1e-4 * self.w1

        # Adam update
        opt_state["t"] += 1
        t = opt_state["t"]
        params = [
            ("w1", self.w1, dw1),
            ("b1", self.b1, db1),
            ("w2", self.w2, dw2),
            ("b2", self.b2, db2),
            ("w_cls", self.w_cls, dw_cls),
            ("b_cls", self.b_cls, db_cls),
        ]
        b1_adam, b2_adam, eps = 0.9, 0.999, 1e-8
        for name, param, grad in params:
            m = opt_state["m"].setdefault(name, np.zeros_like(param))
            v = opt_state["v"].setdefault(name, np.zeros_like(param))
            m[:] = b1_adam * m + (1.0 - b1_adam) * grad
            v[:] = b2_adam * v + (1.0 - b2_adam) * (grad * grad)
            m_hat = m / (1.0 - b1_adam ** t)
            v_hat = v / (1.0 - b2_adam ** t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

        return float(loss)

    def predict_with_gradcam(self, x_single: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Run single-image inference (shape (1, 1, 128, 128)), compute exact Grad-CAM map
        upsampled to (128, 128), and compute standardized OOD distance in GAP feature space.
        """
        probs, cache = self.forward(x_single)
        prob_vec = probs[0]
        pred_idx = int(np.argmax(prob_vec))
        feat_maps = cache["p2"][0]  # (16, 16, 16)
        weights = self.w_cls[:, pred_idx]  # (16,)
        cam = np.tensordot(weights, feat_maps, axes=(0, 0))  # (16, 16)
        cam = np.maximum(0.0, cam)
        if float(cam.max()) > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_pil = Image.fromarray((cam * 255.0).astype(np.uint8), mode="L").resize(
            (TARGET_SIZE, TARGET_SIZE), Image.Resampling.BICUBIC
        )
        cam_full = np.asarray(cam_pil, dtype=np.float32) / 255.0

        gap_vec = cache["gap"][0]
        z_dist = np.abs((gap_vec - self.feat_mean) / (self.feat_std + 1e-4))
        ood_score = float(np.sqrt(np.mean(z_dist ** 2)))
        return prob_vec, cam_full, ood_score

    def save_npz(self, path: str) -> None:
        np.savez(
            path,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            w_cls=self.w_cls,
            b_cls=self.b_cls,
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
        )

    @classmethod
    def load_npz(cls, path: str) -> "SpatialGAPCNN":
        data = np.load(path)
        obj = cls()
        obj.w1 = data["w1"].astype(np.float32)
        obj.b1 = data["b1"].astype(np.float32)
        obj.w2 = data["w2"].astype(np.float32)
        obj.b2 = data["b2"].astype(np.float32)
        obj.w_cls = data["w_cls"].astype(np.float32)
        obj.b_cls = data["b_cls"].astype(np.float32)
        obj.feat_mean = data["feat_mean"].astype(np.float32)
        obj.feat_std = data["feat_std"].astype(np.float32)
        return obj


def extract_radiomics_features(x_batch: np.ndarray) -> np.ndarray:
    """
    Extract 44 interpretable spatial & texture radiomics features from preprocessed
    (B, 1, 128, 128) radiographs:
      - 4x4 spatial zone mean & std (32 features)
      - Left vs Right lung zone asymmetry differences (4 features)
      - Center vs peripheral intensity ratio + Sobel gradient magnitude mean/std (4 features)
      - Laplacian texture energy across upper/mid/lower zones (4 features)
    """
    bsz = x_batch.shape[0]
    imgs = x_batch[:, 0, :, :]  # (B, 128, 128)
    feats: List[np.ndarray] = []

    # 4x4 grid (32x32 blocks)
    grid = imgs.reshape(bsz, 4, 32, 4, 32)
    z_mean = grid.mean(axis=(2, 4)).reshape(bsz, 16)
    z_std = grid.std(axis=(2, 4)).reshape(bsz, 16)
    feats.extend([z_mean, z_std])

    # Left vs right asymmetry across 4 horizontal bands
    grid_2d = grid.mean(axis=(2, 4))  # (B, 4, 4)
    asym_outer = np.abs(grid_2d[:, :, 0] - grid_2d[:, :, 3])
    feats.append(asym_outer)  # (B, 4)

    # Sobel-like gradient & Laplacian energy
    gx = imgs[:, :, 1:] - imgs[:, :, :-1]
    gy = imgs[:, 1:, :] - imgs[:, :-1, :]
    grad_mean = (np.abs(gx).mean(axis=(1, 2)) + np.abs(gy).mean(axis=(1, 2))) * 0.5
    grad_std = (np.abs(gx).std(axis=(1, 2)) + np.abs(gy).std(axis=(1, 2))) * 0.5

    lap = (
        -4.0 * imgs[:, 1:-1, 1:-1]
        + imgs[:, :-2, 1:-1]
        + imgs[:, 2:, 1:-1]
        + imgs[:, 1:-1, :-2]
        + imgs[:, 1:-1, 2:]
    )
    lap_energy = np.abs(lap).mean(axis=(1, 2))
    center_mean = imgs[:, 32:96, 32:96].mean(axis=(1, 2))
    periph_mean = imgs[:, :24, :].mean(axis=(1, 2))
    center_ratio = center_mean - periph_mean

    feats.append(np.stack([grad_mean, grad_std, lap_energy, center_ratio], axis=1))

    # Zonal texture energy (4 horizontal bands)
    lap_pad = np.pad(np.abs(lap), ((0, 0), (1, 1), (1, 1)), mode="edge")
    band_lap = lap_pad.reshape(bsz, 4, 32, 128).mean(axis=(2, 3))
    feats.append(band_lap)

    return np.concatenate(feats, axis=1).astype(np.float32)


def compute_occlusion_map(pipeline, x_single: np.ndarray, target_class_idx: int, grid_size: int = 8) -> np.ndarray:
    """
    Perturbation-based explainability for Radiomics-MLP:
    Slides a neutral patch across an 8x8 grid and measures drop in P(target_class).
    """
    base_feat = extract_radiomics_features(x_single)
    base_prob = float(pipeline.predict_proba(base_feat)[0, target_class_idx])

    step = TARGET_SIZE // grid_size
    occluded_batch = []
    for gy in range(grid_size):
        for gx in range(grid_size):
            mod = x_single[0, 0].copy()
            mod[gy * step : (gy + 1) * step, gx * step : (gx + 1) * step] = 0.0
            occluded_batch.append(mod[np.newaxis, :, :])
    occ_arr = np.stack(occluded_batch, axis=0)
    occ_feats = extract_radiomics_features(occ_arr)
    occ_probs = pipeline.predict_proba(occ_feats)[:, target_class_idx]

    importance = np.maximum(0.0, base_prob - occ_probs).reshape(grid_size, grid_size)
    if float(importance.max()) > 1e-8:
        importance = (importance - importance.min()) / (importance.max() - importance.min() + 1e-8)
    imp_pil = Image.fromarray((importance * 255.0).astype(np.uint8), mode="L").resize(
        (TARGET_SIZE, TARGET_SIZE), Image.Resampling.BICUBIC
    )
    return np.asarray(imp_pil, dtype=np.float32) / 255.0
