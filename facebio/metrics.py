"""Biometric evaluation: identification (rank-k, CMC) and verification
(genuine / impostor scores, ROC, DET, FAR, FRR, EER, d-prime).

Conventions: a higher score means "more likely the same person". A comparison
is accepted when score >= threshold.
FAR (false accept rate)  = fraction of impostor scores >= threshold.
FRR (false reject rate)  = fraction of genuine scores  <  threshold.
"""
from __future__ import annotations

import numpy as np


def cmc(scores: np.ndarray, true_cols: np.ndarray) -> np.ndarray:
    """Cumulative Match Characteristic. scores: (n_probe, n_subjects);
    true_cols: column index of each probe's true subject. Returns an array c
    where c[k-1] = fraction of probes whose true subject is within the top k.
    Ties count against the probe (pessimistic rank)."""
    true_s = scores[np.arange(len(scores)), true_cols]
    rank = (scores >= true_s[:, None]).sum(axis=1)  # 1 = best
    n_subj = scores.shape[1]
    return np.array([(rank <= k).mean() for k in range(1, n_subj + 1)])


def genuine_impostor(scores: np.ndarray, true_cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a probe x subject score matrix into genuine (probe vs own subject)
    and impostor (probe vs every other subject) scores."""
    mask = np.zeros(scores.shape, dtype=bool)
    mask[np.arange(len(scores)), true_cols] = True
    return scores[mask], scores[~mask]


def far_frr(genuine: np.ndarray, impostor: np.ndarray, thresholds: np.ndarray | None = None):
    """FAR and FRR at each threshold (all distinct scores by default, ascending)."""
    genuine = np.sort(np.asarray(genuine, float))
    impostor = np.sort(np.asarray(impostor, float))
    if thresholds is None:
        thresholds = np.unique(np.concatenate([genuine, impostor]))
        thresholds = np.concatenate([thresholds, [np.inf]])
    far = 1 - np.searchsorted(impostor, thresholds, side="left") / len(impostor)
    frr = np.searchsorted(genuine, thresholds, side="left") / len(genuine)
    return thresholds, far, frr


def eer(genuine, impostor) -> tuple[float, float]:
    """Equal error rate and its threshold. The EER is read where the FAR and
    FRR curves cross, interpolating linearly between neighbouring thresholds."""
    t, far, frr = far_frr(genuine, impostor)
    d = far - frr  # decreasing from +1 to -1
    i = int(np.argmax(d <= 0))
    if i == 0:
        return float((far[0] + frr[0]) / 2), float(t[0])
    d0, d1 = d[i - 1], d[i]
    a = d0 / (d0 - d1) if d0 != d1 else 0.0
    e = (1 - a) * (far[i - 1] + frr[i - 1]) / 2 + a * (far[i] + frr[i]) / 2
    thr = t[i - 1] if not np.isfinite(t[i]) else (1 - a) * t[i - 1] + a * t[i]
    return float(e), float(thr)


def frr_at_far(genuine, impostor, target_far: float) -> float:
    """Lowest FRR among thresholds whose FAR <= target_far."""
    _, far, frr = far_frr(genuine, impostor)
    ok = far <= target_far + 1e-15
    return float(frr[ok].min())


def far_at_frr(genuine, impostor, target_frr: float) -> float:
    """Lowest FAR among thresholds whose FRR <= target_frr."""
    _, far, frr = far_frr(genuine, impostor)
    ok = frr <= target_frr + 1e-15
    return float(far[ok].min())


def roc_auc(genuine, impostor) -> float:
    """Area under the ROC = P(genuine > impostor) + 0.5 P(tie) (Mann-Whitney)."""
    g = np.asarray(genuine, float)
    i = np.sort(np.asarray(impostor, float))
    lo = np.searchsorted(i, g, side="left")
    hi = np.searchsorted(i, g, side="right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(g) * len(i)))


def d_prime(genuine, impostor) -> float:
    """Decidability index d' = |mu_g - mu_i| / sqrt((var_g + var_i) / 2)."""
    g, i = np.asarray(genuine, float), np.asarray(impostor, float)
    return float(abs(g.mean() - i.mean()) / np.sqrt((g.var() + i.var()) / 2 + 1e-300))


def verification_report(genuine, impostor) -> dict:
    e, thr = eer(genuine, impostor)
    return {
        "eer": e,
        "eer_threshold": thr,
        "frr_at_far_1pct": frr_at_far(genuine, impostor, 0.01),
        "frr_at_far_0.1pct": frr_at_far(genuine, impostor, 0.001),
        "far_at_frr_1pct": far_at_frr(genuine, impostor, 0.01),
        "auc": roc_auc(genuine, impostor),
        "d_prime": d_prime(genuine, impostor),
        "n_genuine": int(len(genuine)),
        "n_impostor": int(len(impostor)),
    }


def identification_report(scores, true_cols) -> dict:
    c = cmc(scores, true_cols)
    return {"rank1": float(c[0]), "rank5": float(c[min(4, len(c) - 1)]), "cmc": c.tolist()}
