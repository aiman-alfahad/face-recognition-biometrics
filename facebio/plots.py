"""Figures for results/figures (matplotlib, Agg-friendly)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

from .metrics import far_frr  # noqa: E402

COLORS = {"Eigenfaces": "#1f77b4", "Fisherfaces": "#d62728", "LBPH": "#2ca02c", "Fusion": "#6f42c1"}


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_samples(images, labels, path, n_subjects=8):
    fig, ax = plt.subplots(n_subjects // 4 * 2, 10, figsize=(10, n_subjects // 4 * 2 * 1.1))
    subjects = np.unique(labels)[:n_subjects]
    for r, s in enumerate(subjects):
        idx = np.flatnonzero(labels == s)[:5]
        for c, i in enumerate(idx):
            a = ax[r // 2, (r % 2) * 5 + c]
            a.imshow(images[i], cmap="gray", vmin=0, vmax=1)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("ORL / AT&T faces: 5 of the 10 images of 8 subjects", fontsize=10)
    _save(fig, path)


def plot_basis(eig, fisher, shape, path, n=8):
    fig, ax = plt.subplots(2, n + 1, figsize=(n + 1, 2.4))
    ax[0, 0].imshow(eig.mean_.reshape(shape), cmap="gray")
    ax[0, 0].set_title("mean", fontsize=8)
    ax[1, 0].axis("off")
    for k in range(n):
        ax[0, k + 1].imshow(eig.components_[k].reshape(shape), cmap="RdBu_r")
        ax[0, k + 1].set_title(f"PC {k + 1}", fontsize=8)
        ax[1, k + 1].imshow(fisher.fisherfaces_[k].reshape(shape), cmap="RdBu_r")
        ax[1, k + 1].set_title(f"LD {k + 1}", fontsize=8)
    for a in ax.ravel():
        a.set_xticks([]), a.set_yticks([])
    ax[0, 1].set_ylabel("Eigenfaces", fontsize=8)
    ax[1, 1].set_ylabel("Fisherfaces", fontsize=8)
    _save(fig, path)


def plot_cmc(cmc_means: dict, path, max_rank=10):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    r = np.arange(1, max_rank + 1)
    for m, c in cmc_means.items():
        ax.plot(r, np.array(c[:max_rank]) * 100, "o-", ms=4, label=m, color=COLORS.get(m))
    ax.set_xlabel("rank")
    ax.set_ylabel("identification rate (%)")
    ax.set_title("CMC curve (mean over random splits)")
    ax.set_xticks(r)
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, path)


def plot_roc_det(scores: dict, path):
    """scores: method -> (genuine, impostor)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    eps = 1e-4
    for m, (g, i) in scores.items():
        _, far, frr = far_frr(g, i)
        a1.semilogx(np.clip(far, eps, 1) * 100, (1 - frr) * 100, label=m, color=COLORS.get(m))
        a2.plot(norm.ppf(np.clip(far, eps, 1 - eps)), norm.ppf(np.clip(frr, eps, 1 - eps)), label=m, color=COLORS.get(m))
    a1.set_xlabel("FAR (%)")
    a1.set_ylabel("genuine accept rate (%)")
    a1.set_title("ROC (split 0)")
    a1.grid(alpha=0.3, which="both")
    a1.legend()
    ticks = np.array([0.1, 0.5, 1, 2, 5, 10, 20, 40]) / 100
    a2.set_xticks(norm.ppf(ticks), [f"{t * 100:g}" for t in ticks])
    a2.set_yticks(norm.ppf(ticks), [f"{t * 100:g}" for t in ticks])
    a2.set_xlim(norm.ppf(0.0005), norm.ppf(0.5))
    a2.set_ylim(norm.ppf(0.0005), norm.ppf(0.5))
    lim = a2.get_xlim()
    a2.plot(lim, lim, "k:", lw=0.8)
    a2.set_xlabel("FAR (%)")
    a2.set_ylabel("FRR (%)")
    a2.set_title("DET (split 0, normal-deviate axes)")
    a2.grid(alpha=0.3)
    a2.legend()
    _save(fig, path)


def plot_score_hists(scores: dict, eers: dict, path):
    ms = list(scores)
    fig, ax = plt.subplots(1, len(ms), figsize=(3.4 * len(ms), 3.2))
    for a, m in zip(ax, ms):
        g, i = scores[m]
        bins = np.linspace(min(g.min(), i.min()), max(g.max(), i.max()), 40)
        a.hist(i, bins, density=True, alpha=0.55, color="#888", label="impostor")
        a.hist(g, bins, density=True, alpha=0.65, color=COLORS.get(m), label="genuine")
        a.axvline(eers[m][1], color="k", ls="--", lw=1, label="EER threshold")
        a.set_title(f"{m}  (EER {eers[m][0] * 100:.1f}%)", fontsize=9)
        a.set_xlabel("score")
        a.legend(fontsize=7)
    _save(fig, path)


def plot_sweeps(eig_sweep: dict, fisher_ablation: dict, gallery: dict, path):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    k = [int(x) for x in eig_sweep]
    ax[0].errorbar(k, [eig_sweep[str(x)]["mean"] * 100 for x in k], [eig_sweep[str(x)]["std"] * 100 for x in k],
                   marker="o", capsize=3, color=COLORS["Eigenfaces"])
    ax[0].set_xlabel("number of eigenfaces")
    ax[0].set_ylabel("rank-1 (%)")
    ax[0].set_title("Eigenfaces: components")
    d = [int(x) for x in fisher_ablation]
    ax[1].errorbar(d, [fisher_ablation[str(x)]["mean"] * 100 for x in d], [fisher_ablation[str(x)]["std"] * 100 for x in d],
                   marker="o", capsize=3, color=COLORS["Fisherfaces"])
    ax[1].set_xlabel("PCA dimension before LDA (160 = N - c)")
    ax[1].set_title("Fisherfaces: PCA dimension")
    for m, v in gallery.items():
        n = [int(x) for x in v]
        ax[2].errorbar(n, [v[str(x)]["mean"] * 100 for x in n], [v[str(x)]["std"] * 100 for x in n],
                       marker="o", capsize=3, label=m, color=COLORS.get(m))
    ax[2].set_xlabel("gallery images per subject")
    ax[2].set_title("Effect of enrolment size")
    ax[2].legend()
    for a in ax:
        a.grid(alpha=0.3)
    _save(fig, path)


def plot_robustness(rob: dict, path, examples=None):
    titles = {"noise": "Gaussian noise (sigma)", "occlusion": "occluded area (fraction)",
              "side_light": "side-light strength"}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, (p, r) in zip(ax, rob.items()):
        for m in ("Eigenfaces", "Fisherfaces", "LBPH"):
            a.errorbar(r["levels"], [x["mean"] * 100 for x in r[m]], [x["std"] * 100 for x in r[m]],
                       marker="o", capsize=3, label=m, color=COLORS[m])
        a.set_xlabel(titles.get(p, p))
        a.set_ylim(0, 102)
        a.grid(alpha=0.3)
    ax[0].set_ylabel("rank-1 (%)")
    ax[0].legend()
    _save(fig, path)


def plot_perturb_examples(img, funcs, path):
    """funcs: list of (title, image)."""
    fig, ax = plt.subplots(1, len(funcs), figsize=(1.6 * len(funcs), 1.9))
    for a, (t, im) in zip(ax, funcs):
        a.imshow(im, cmap="gray", vmin=0, vmax=1)
        a.set_title(t, fontsize=7)
        a.axis("off")
    _save(fig, path)


def plot_cancelable(first: dict, summary: dict, path):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    m = first["n_bits"]
    bins = np.arange(0, m + 2) / m - 0.5 / m
    g, i = first["stolen_key"]
    _, il = first["legitimate_keys"]
    ax[0].hist(i, bins, density=True, alpha=0.5, color="#888", label="impostor, stolen key")
    ax[0].hist(il, bins, density=True, alpha=0.5, color="#ff7f0e", label="impostor, own key")
    ax[0].hist(g, bins, density=True, alpha=0.6, color="#2ca02c", label="genuine")
    ax[0].axvline(first["threshold"], color="k", ls="--", lw=1)
    ax[0].set_title(f"BioHash ({m} bits) scores, split 0", fontsize=9)
    ax[0].set_xlabel("Hamming similarity")
    ax[0].legend(fontsize=7)
    mated, non = first["cross_key"]
    ax[1].hist(non, bins, density=True, alpha=0.5, color="#888", label="different faces, keys A/B")
    ax[1].hist(mated, bins, density=True, alpha=0.6, color="#1f77b4", label="same face, keys A/B")
    ax[1].hist(first["revoked_old_vs_new"], bins, density=True, histtype="step", lw=2, color="#d62728",
               label="leaked template vs new key")
    ax[1].axvline(first["threshold"], color="k", ls="--", lw=1)
    auc = summary["unlinkability"]["auc_mated_vs_nonmated"]["mean"]
    ax[1].set_title(f"Unlinkability & revocability (AUC {auc:.2f})", fontsize=9)
    ax[1].set_xlabel("Hamming similarity")
    ax[1].legend(fontsize=7)
    sw = summary["bits_sweep_stolen_key_eer"]
    b = [int(x) for x in sw]
    ax[2].errorbar(b, [sw[str(x)]["mean"] * 100 for x in b], [sw[str(x)]["std"] * 100 for x in b],
                   marker="o", capsize=3, color="#6f42c1", label="BioHash, stolen key")
    base = summary["unprotected"]["eer"]["mean"] * 100
    ax[2].axhline(base, color=COLORS["Fisherfaces"], ls="--", label=f"unprotected Fisherfaces ({base:.1f}%)")
    ax[2].set_xlabel("BioHash length (bits)")
    ax[2].set_ylabel("EER (%)")
    ax[2].set_title("Template length vs accuracy", fontsize=9)
    ax[2].grid(alpha=0.3)
    ax[2].legend(fontsize=7)
    _save(fig, path)
