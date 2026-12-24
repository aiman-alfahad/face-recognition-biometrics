"""Image perturbations for robustness tests (applied to probe images only)."""
from __future__ import annotations

import numpy as np


def gaussian_noise(images: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Additive white Gaussian noise with standard deviation sigma (images in [0, 1])."""
    return np.clip(images + rng.normal(0, sigma, images.shape), 0, 1)


def occlusion(images: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Black square covering `fraction` of the image area at a random position."""
    out = images.copy()
    n, h, w = images.shape
    side = int(round(np.sqrt(fraction) * min(h, w)))
    if side <= 0:
        return out
    for k in range(n):
        y = rng.integers(0, h - side + 1)
        x = rng.integers(0, w - side + 1)
        out[k, y:y + side, x:x + side] = 0.0
    return out


def side_light(images: np.ndarray, strength: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Directional illumination change: multiply by a horizontal ramp that goes
    from (1 - strength) on one side to 1 on the other (side chosen at random)."""
    n, h, w = images.shape
    ramp = np.linspace(1 - strength, 1.0, w)
    out = np.empty_like(images)
    for k in range(n):
        r = ramp if (rng is None or rng.random() < 0.5) else ramp[::-1]
        out[k] = images[k] * r[None, :]
    return np.clip(out, 0, 1)


def brightness(images: np.ndarray, delta: float, rng=None) -> np.ndarray:
    """Global brightness shift."""
    return np.clip(images + delta, 0, 1)


PERTURBATIONS = {
    "noise": (gaussian_noise, [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]),
    "occlusion": (occlusion, [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]),
    "side_light": (side_light, [0.0, 0.2, 0.4, 0.6, 0.8, 0.9]),
}
