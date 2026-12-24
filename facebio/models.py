"""Face recognition methods written from scratch in NumPy / SciPy.

All recognisers share one interface:

    rec.fit(images, labels)          # images: (n, h, w) floats in [0, 1]
    F = rec.transform(images)        # (n, d) feature vectors
    S = rec.similarity(Fp, Fg)       # (n_probe, n_gallery), higher = more similar

`subject_scores` turns image-to-image similarities into one score per enrolled
subject (the best match among that subject's gallery images), which is what
both identification (rank the subjects) and verification (compare the claimed
subject's score with a threshold) use.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def _flat(images: np.ndarray) -> np.ndarray:
    return np.asarray(images, dtype=np.float64).reshape(len(images), -1)


def cosine_similarity(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return A @ B.T


class Eigenfaces:
    """PCA ("Eigenfaces", Turk & Pentland 1991) + cosine similarity.

    n_components: number of principal axes kept. skip: number of leading axes
    dropped (the first ones often encode illumination; default 0).
    """

    name = "Eigenfaces"

    def __init__(self, n_components: int = 50, skip: int = 0):
        self.n_components = n_components
        self.skip = skip

    def fit(self, images, labels=None):
        X = _flat(images)
        self.mean_ = X.mean(axis=0)
        _, s, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        k = min(self.skip + self.n_components, len(vt))
        # deterministic sign: largest-magnitude loading positive
        signs = np.sign(vt[np.arange(len(vt)), np.argmax(np.abs(vt), axis=1)])
        vt = vt * signs[:, None]
        self.components_ = vt[self.skip:k]
        var = s ** 2
        self.explained_variance_ratio_ = (var / var.sum())[self.skip:k]
        return self

    def transform(self, images):
        return (_flat(images) - self.mean_) @ self.components_.T

    def reconstruct(self, features):
        return features @ self.components_ + self.mean_

    def similarity(self, Fp, Fg):
        return cosine_similarity(Fp, Fg)


class Fisherfaces:
    """PCA followed by Fisher LDA to (c - 1) dimensions ("Fisherfaces",
    Belhumeur, Hespanha & Kriegman 1997) + cosine similarity.

    pca_components: PCA dimension before LDA. The textbook choice is N - c,
    but with only a few images per subject that leaves directions with almost
    zero within-class variance and LDA over-fits them (see the ablation in the
    README). "auto" (default) picks the dimension from `candidates` by
    leave-one-image-out nearest-neighbour accuracy on the training images
    only, so the test probes are never used for this choice.
    """

    name = "Fisherfaces"
    candidates = (40, 60, 80, 100, 120)

    def __init__(self, n_components: int | None = None, pca_components="auto"):
        self.n_components = n_components
        self.pca_components = pca_components

    def _select_pca(self, images, labels) -> int:
        labels = np.asarray(labels)
        classes = np.unique(labels)
        pos = np.zeros(len(labels), dtype=int)  # index of each image within its subject
        for k in classes:
            idx = np.flatnonzero(labels == k)
            pos[idx] = np.arange(len(idx))
        n_folds = int(np.bincount(labels).min()) if labels.min() >= 0 else 2
        if n_folds < 3:
            # too few images per subject to cross-validate: keep half of the
            # N - c dimensions (N - c itself over-fits, see README)
            self.selection_accuracy_ = float("nan")
            return max(1, min(self.candidates[0], (len(labels) - len(classes)) // 2))
        best, best_acc = None, -1.0
        for p in self.candidates:
            correct = 0
            for f in range(n_folds):
                tr, va = pos != f, pos == f
                n_tr = int(tr.sum())
                if p > n_tr - len(classes):
                    correct = -1
                    break
                m = Fisherfaces(self.n_components, p).fit(images[tr], labels[tr])
                S = m.similarity(m.transform(images[va]), m.transform(images[tr]))
                correct += int((labels[tr][S.argmax(axis=1)] == labels[va]).sum())
            if correct > best_acc:
                best, best_acc = p, correct
        self.selection_accuracy_ = best_acc / len(labels)
        return best

    def fit(self, images, labels):
        labels = np.asarray(labels)
        classes = np.unique(labels)
        c, n = len(classes), len(labels)
        p = self.pca_components
        if p == "auto":
            p = self._select_pca(np.asarray(images), labels)
        p = n - c if p is None else min(int(p), n - c)
        self.pca_dim_ = p
        self.pca_ = Eigenfaces(n_components=p).fit(images)
        Y = self.pca_.transform(images)
        mu = Y.mean(axis=0)
        d = Y.shape[1]
        Sw = np.zeros((d, d))
        Sb = np.zeros((d, d))
        for k in classes:
            Yk = Y[labels == k]
            mk = Yk.mean(axis=0)
            D = Yk - mk
            Sw += D.T @ D
            m = (mk - mu)[:, None]
            Sb += len(Yk) * (m @ m.T)
        Sw += 1e-6 * np.trace(Sw) / d * np.eye(d)  # tiny ridge for numerical safety
        w, V = eigh(Sb, Sw)
        order = np.argsort(w)[::-1]
        k = self.n_components or (c - 1)
        V = V[:, order[:k]]
        V = V * np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
        self.W_ = V
        self.eigenvalues_ = w[order[:k]]
        return self

    def transform(self, images):
        return self.pca_.transform(images) @ self.W_

    @property
    def fisherfaces_(self):
        """Fisherface basis images in pixel space, (k, h*w)."""
        return (self.pca_.components_.T @ self.W_).T

    def similarity(self, Fp, Fg):
        return cosine_similarity(Fp, Fg)


# --------------------------------------------------------------------------- LBP
def _uniform_table() -> np.ndarray:
    """Map 8-bit LBP codes to 59 bins: 58 uniform patterns + 1 for the rest."""
    table = np.full(256, 58, dtype=np.int64)
    k = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            table[code] = k
            k += 1
    assert k == 58
    return table


_UNIFORM = _uniform_table()
# neighbour offsets (dy, dx), clockwise from top-left
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp_codes(img: np.ndarray) -> np.ndarray:
    """Basic 3x3 LBP (Ojala et al.) on the interior pixels: (h-2, w-2) codes 0..255."""
    c = img[1:-1, 1:-1]
    h, w = img.shape
    code = np.zeros(c.shape, dtype=np.int64)
    for bit, (dy, dx) in enumerate(_OFFSETS):
        nb = img[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        code |= (nb >= c).astype(np.int64) << bit
    return code


def lbp_histogram(img: np.ndarray, grid: int = 8) -> np.ndarray:
    """Concatenated uniform-LBP histograms over a grid x grid layout of cells,
    each cell histogram normalised to sum 1. Length grid*grid*59."""
    u = _UNIFORM[lbp_codes(img)]
    h, w = u.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    out = []
    for i in range(grid):
        for j in range(grid):
            cell = u[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].ravel()
            hist = np.bincount(cell, minlength=59).astype(np.float64)
            out.append(hist / max(hist.sum(), 1))
    return np.concatenate(out)


def chi2_distance(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Chi-square distance sum((a-b)^2 / (a+b)) between all rows of A and B."""
    D = np.empty((len(A), len(B)))
    for i, a in enumerate(A):
        num = (a - B) ** 2
        den = a + B
        D[i] = np.sum(np.divide(num, den, out=np.zeros_like(num), where=den > 0), axis=1)
    return D


class LBPH:
    """Local Binary Pattern Histograms (Ahonen, Hadid & Pietikainen 2004/2006)
    with chi-square distance. Similarity is the negative distance."""

    name = "LBPH"

    def __init__(self, grid: int = 8):
        self.grid = grid

    def fit(self, images, labels=None):
        return self

    def transform(self, images):
        return np.array([lbp_histogram(im, self.grid) for im in images])

    def similarity(self, Fp, Fg):
        return -chi2_distance(Fp, Fg)


# ----------------------------------------------------------------- matching
def subject_scores(S: np.ndarray, gallery_labels: np.ndarray, subjects: np.ndarray | None = None) -> np.ndarray:
    """Per-subject score = best similarity among that subject's gallery images.
    Returns (n_probe, n_subjects) with columns in the order of `subjects`."""
    gallery_labels = np.asarray(gallery_labels)
    if subjects is None:
        subjects = np.unique(gallery_labels)
    return np.stack([S[:, gallery_labels == s].max(axis=1) for s in subjects], axis=1)


def znorm_params(rec, Fg: np.ndarray, gallery_labels: np.ndarray) -> tuple[float, float]:
    """Mean/std of impostor scores computed on the gallery only (gallery vs
    gallery, different subjects). Used to put methods on a common scale for
    fusion without looking at the test probes."""
    S = rec.similarity(Fg, Fg)
    diff = gallery_labels[:, None] != gallery_labels[None, :]
    v = S[diff]
    return float(v.mean()), float(v.std() + 1e-12)


def build(name: str):
    name = name.lower()
    if name in ("eigenfaces", "pca"):
        return Eigenfaces()
    if name in ("fisherfaces", "lda"):
        return Fisherfaces()
    if name == "lbph":
        return LBPH()
    raise ValueError(name)
