from __future__ import annotations

import numpy as np
from scipy.linalg import svdvals
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr


def _center_scaled(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected a nonempty finite matrix")
    scale = np.max(np.abs(x))
    if scale:
        x = x / scale
    return x - x.mean(axis=0, keepdims=True)


def _normalized_energy(x: np.ndarray) -> np.ndarray:
    singular = svdvals(_center_scaled(x))
    if singular[0] == 0:
        return np.full_like(singular, np.nan)
    energy = np.square(singular / singular[0])
    return energy / energy.sum()


def participation_ratio(x: np.ndarray) -> float:
    energy = _normalized_energy(x)
    return float(1 / np.square(energy).sum())


def anisotropy(x: np.ndarray) -> float:
    return float(_normalized_energy(x)[0])


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x, y = _center_scaled(x), _center_scaled(y)
    if len(x) != len(y):
        raise ValueError("paired matrices must have equal row counts")
    if len(x) <= min(x.shape[1], y.shape[1]):
        gx, gy = x @ x.T, y @ y.T
        numerator = np.sum(gx * gy)
        denominator = np.linalg.norm(gx) * np.linalg.norm(gy)
    else:
        numerator = np.linalg.norm(x.T @ y) ** 2
        denominator = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    return float(np.clip(numerator / denominator, 0., 1.)) if denominator else float("nan")


def rsa_spearman(x: np.ndarray, y: np.ndarray) -> float:
    dx = pdist(x, metric="cosine")
    dy = pdist(y, metric="cosine")
    corr, _ = spearmanr(dx, dy)
    return float(corr)


def cosine_distance_matrix(x: np.ndarray) -> np.ndarray:
    return squareform(pdist(x, metric="cosine"))


def knn_overlap(x: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    if len(x) != len(y):
        raise ValueError("paired matrices must have equal row counts")
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    n = len(x)
    if n <= 2:
        return float("nan")
    k = min(k, n - 1)
    dx, dy = cosine_distance_matrix(x), cosine_distance_matrix(y)
    if not np.isfinite(dx).all() or not np.isfinite(dy).all():
        return float("nan")
    np.fill_diagonal(dx, np.inf)
    np.fill_diagonal(dy, np.inf)
    scores = []
    for i in range(n):
        nx = set(np.argsort(dx[i], kind="stable")[:k])
        ny = set(np.argsort(dy[i], kind="stable")[:k])
        scores.append(len(nx & ny) / len(nx | ny))
    return float(np.mean(scores))


def procrustes_residual(x: np.ndarray, y: np.ndarray) -> float:
    x, y = _center_scaled(x), _center_scaled(y)
    n = len(x)
    if n != len(y):
        raise ValueError("paired matrices must have equal row counts")
    if n <= 2:
        return float("nan")
    x_norm, y_norm = np.linalg.norm(x), np.linalg.norm(y)
    if not x_norm or not y_norm:
        return float("nan")
    x, y = x / x_norm, y / y_norm
    # Zero-padding to a common feature space gives the same nuclear norm.
    # Reduced QR avoids constructing a wide cross-covariance for wide inputs.
    _, rx = np.linalg.qr(x.T, mode="reduced")
    _, ry = np.linalg.qr(y.T, mode="reduced")
    agreement = svdvals(rx @ ry.T).sum()
    return float(np.sqrt(max(0., 2. - 2. * agreement) / n))
