"""Datasets: the public ORL / AT&T "Olivetti faces" database and a small
synthetic fixture for tests.

The ORL database (AT&T Laboratories Cambridge, 1992-1994) has 40 subjects x 10
grey-level images. We use the widely mirrored 64x64 version (the MATLAB file
published by Sam Roweis and redistributed on figshare). It is downloaded on
first use into a cache folder and checked with SHA-256; it is never stored in
this repository.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OLIVETTI_URL = "https://ndownloader.figshare.com/files/5976027"
OLIVETTI_SHA256 = "b612fb967f2dc77c9c62d3e1266e0c73d5fca46a4b8906c18e454d41af987794"
OLIVETTI_FILE = "olivettifaces.mat"


@dataclass
class FaceSet:
    """Images as float64 in [0, 1], shape (n, h, w); integer labels (n,)."""

    images: np.ndarray
    labels: np.ndarray
    name: str = "faces"

    @property
    def n_subjects(self) -> int:
        return int(len(np.unique(self.labels)))

    @property
    def shape(self) -> tuple:
        return self.images.shape[1:]


def default_cache_dir() -> Path:
    env = os.environ.get("FACEBIO_DATA")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "facebio"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_olivetti(cache_dir: str | Path | None = None, download: bool = True) -> Path:
    """Return the path of the verified Olivetti .mat file, downloading it if needed."""
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / OLIVETTI_FILE
    if path.exists() and _sha256(path) == OLIVETTI_SHA256:
        return path
    if not download:
        raise FileNotFoundError(
            f"{path} not found (or checksum mismatch). Run with download enabled, or "
            f"download {OLIVETTI_URL} manually to that path.")
    tmp = path.with_suffix(".part")
    print(f"Downloading ORL/Olivetti faces from {OLIVETTI_URL} ...")
    with urllib.request.urlopen(OLIVETTI_URL, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    digest = _sha256(tmp)
    if digest != OLIVETTI_SHA256:
        tmp.unlink(missing_ok=True)
        raise IOError(f"checksum mismatch for downloaded file: {digest}")
    tmp.replace(path)
    return path


def load_olivetti(cache_dir: str | Path | None = None, download: bool = True) -> FaceSet:
    """Load the 400 ORL/Olivetti faces (40 subjects x 10 images, 64x64)."""
    from scipy.io import loadmat

    mat = loadmat(fetch_olivetti(cache_dir, download))
    faces = mat["faces"].T.reshape(-1, 64, 64).transpose(0, 2, 1)  # column-major -> upright
    images = faces.astype(np.float64) / 255.0
    labels = np.repeat(np.arange(40), 10)
    return FaceSet(images, labels, "ORL/Olivetti")


def synthetic_faces(n_subjects: int = 8, per_subject: int = 6, size: int = 32,
                    noise: float = 0.04, shift: int = 0, seed: int = 0) -> FaceSet:
    """Tiny procedurally generated face-like images for unit tests (no network).

    Each subject is a random smooth "identity" pattern (ellipse + eyes + mouth
    at subject-specific positions); each sample adds an optional shift of up
    to `shift` pixels, a brightness change and pixel noise.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1) * 2 - 1
    imgs, labels = [], []
    for s in range(n_subjects):
        p = rng.uniform(-1, 1, 8)
        base = np.exp(-((xx / (0.65 + 0.1 * p[0])) ** 2 + (yy / (0.85 + 0.1 * p[1])) ** 2) * 2)
        for ex in (-1, 1):
            base -= 0.6 * np.exp(-(((xx - ex * (0.35 + 0.1 * p[2])) / 0.12) ** 2
                                   + ((yy + 0.25 + 0.1 * p[3]) / 0.08) ** 2))
        base -= 0.5 * np.exp(-((xx / (0.25 + 0.1 * p[4])) ** 2 + ((yy - 0.45 - 0.1 * p[5]) / 0.06) ** 2))
        base += 0.3 * np.sin(3 * xx * p[6] + 2 * yy * p[7])
        for _ in range(per_subject):
            dx, dy = rng.integers(-shift, shift + 1, 2)
            img = np.roll(np.roll(base, dy, 0), dx, 1) * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05)
            img = img + rng.normal(0, noise, img.shape)
            imgs.append(img)
            labels.append(s)
    imgs = np.array(imgs)
    imgs = (imgs - imgs.min()) / (imgs.max() - imgs.min())
    return FaceSet(imgs, np.array(labels), "synthetic")


def split_per_subject(labels: np.ndarray, n_train: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random per-subject split: n_train images of every subject for the gallery
    (training), the rest as probes. Returns index arrays (train, test)."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for s in np.unique(labels):
        idx = np.flatnonzero(labels == s)
        idx = rng.permutation(idx)
        tr.extend(idx[:n_train])
        te.extend(idx[n_train:])
    return np.array(sorted(tr)), np.array(sorted(te))


def downsample2(images: np.ndarray) -> np.ndarray:
    """2x2 block mean (used for the 32x32 web-demo model)."""
    n, h, w = images.shape
    return images.reshape(n, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
