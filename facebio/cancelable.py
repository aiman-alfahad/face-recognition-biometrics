"""Cancelable biometric templates with BioHashing (Teoh, Ngo & Goh 2004).

A user-specific secret key seeds a random matrix whose columns are made
orthonormal (Gram-Schmidt). The face feature vector is projected on those m
directions and each projection is binarised (bit = projection > 0). Only the
bit string (the BioHash) is stored, never the face features. If a template
leaks, the operator issues a new key and re-enrols: the new BioHash does not
match the old one (revocability), and templates of the same face made with
different keys for different applications cannot be linked (unlinkability).

The pseudo-random generator is a tiny, portable mulberry32 + Box-Muller so the
very same projection can be reproduced bit-for-bit in the JavaScript demo.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

_M32 = 0xFFFFFFFF


def _imul(a: int, b: int) -> int:
    return (a * b) & _M32


class Mulberry32:
    """mulberry32 PRNG (32-bit state); identical output to the JS version."""

    def __init__(self, seed: int):
        self.state = seed & _M32

    def random(self) -> float:
        self.state = (self.state + 0x6D2B79F5) & _M32
        t = self.state
        t = _imul(t ^ (t >> 15), t | 1)
        t = t ^ ((t + _imul(t ^ (t >> 7), t | 61)) & _M32)
        return ((t ^ (t >> 14)) & _M32) / 4294967296.0

    def gauss(self) -> float:
        u1 = 1.0 - self.random()
        u2 = self.random()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def key_matrix(key: int, d: int, m: int) -> np.ndarray:
    """(d, m) matrix with orthonormal columns derived from the secret key."""
    return _key_matrix(int(key), int(d), int(m)).copy()


@lru_cache(maxsize=512)
def _key_matrix(key: int, d: int, m: int) -> np.ndarray:
    """(d, m) matrix with orthonormal columns derived from the secret key.
    Entries are drawn row-major; columns orthonormalised by modified Gram-Schmidt."""
    if m > d:
        raise ValueError("BioHash length m must be <= feature dimension d")
    g = Mulberry32(key)
    R = np.array([[g.gauss() for _ in range(m)] for _ in range(d)])
    for j in range(m):
        v = R[:, j]
        for k in range(j):
            v = v - (R[:, k] @ v) * R[:, k]
        R[:, j] = v / np.linalg.norm(v)
    return R


def biohash(features: np.ndarray, key: int, m: int) -> np.ndarray:
    """BioHash bit strings, shape (n, m), dtype uint8. Features should be
    centred (e.g. PCA/LDA outputs) so that 0 is a sensible threshold."""
    F = np.atleast_2d(np.asarray(features, float))
    R = key_matrix(key, F.shape[1], m)
    return (F @ R > 0).astype(np.uint8)


def hamming_similarity(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """1 - normalised Hamming distance between all rows of A and B (bits)."""
    A = np.atleast_2d(A).astype(np.int64)
    B = np.atleast_2d(B).astype(np.int64)
    m = A.shape[1]
    agree = A @ B.T + (1 - A) @ (1 - B).T
    return agree / m


class CancelableMatcher:
    """Enrol each subject's gallery features under that subject's key and
    compare probes transformed with a chosen key.

    keys: dict subject -> int key.
    """

    def __init__(self, m: int = 32):
        self.m = m

    def enrol(self, F_gallery, gallery_labels, keys: dict):
        self.subjects_ = np.unique(gallery_labels)
        self.templates_ = {s: biohash(F_gallery[gallery_labels == s], keys[s], self.m)
                           for s in self.subjects_}
        return self

    def scores(self, F_probe, probe_keys_per_subject) -> np.ndarray:
        """(n_probe, n_subjects) scores. probe_keys_per_subject(subject) -> key
        used to transform the probes when they are compared with that subject."""
        out = np.empty((len(F_probe), len(self.subjects_)))
        for j, s in enumerate(self.subjects_):
            P = biohash(F_probe, probe_keys_per_subject(s), self.m)
            out[:, j] = hamming_similarity(P, self.templates_[s]).max(axis=1)
        return out
