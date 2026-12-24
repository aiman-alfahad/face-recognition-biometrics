"""End-to-end experiments behind the README numbers (see run_experiment.py)."""
from __future__ import annotations

import time

import numpy as np

from .cancelable import biohash, hamming_similarity
from .datasets import FaceSet, split_per_subject
from .metrics import cmc, eer, genuine_impostor, identification_report, verification_report
from .models import LBPH, Eigenfaces, Fisherfaces, subject_scores, znorm_params
from .perturb import PERTURBATIONS

METHODS = ("Eigenfaces", "Fisherfaces", "LBPH")


def make_recognisers(eig_components: int = 50, lbp_grid: int = 8) -> dict:
    return {"Eigenfaces": Eigenfaces(eig_components), "Fisherfaces": Fisherfaces(),
            "LBPH": LBPH(lbp_grid)}


def _ms(values) -> dict:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "std": float(v.std()), "values": [float(x) for x in v]}


def evaluate_split(data: FaceSet, n_train: int, seed: int, recs: dict | None = None,
                   keep_scores: bool = False) -> dict:
    """Fit every method on one random split and evaluate identification and
    verification on the probes. Also evaluates z-score fusion of the methods
    (normalisation statistics from the gallery only)."""
    recs = recs or make_recognisers()
    tr, te = split_per_subject(data.labels, n_train, seed)
    Xg, yg, Xp, yp = data.images[tr], data.labels[tr], data.images[te], data.labels[te]
    subjects = np.unique(yg)
    cols = np.searchsorted(subjects, yp)
    out, fused, models = {}, 0.0, {}
    for name, rec in recs.items():
        rec.fit(Xg, yg)
        Fg, Fp = rec.transform(Xg), rec.transform(Xp)
        S = subject_scores(rec.similarity(Fp, Fg), yg, subjects)
        mu, sd = znorm_params(rec, Fg, yg)
        fused = fused + (S - mu) / sd
        g, i = genuine_impostor(S, cols)
        out[name] = {**identification_report(S, cols), **verification_report(g, i)}
        if name == "Fisherfaces":
            out[name]["pca_dim"] = int(rec.pca_dim_)
        if keep_scores:
            out[name]["_scores"] = S
        models[name] = (rec, Fg, Fp)
    fused = fused / len(recs)
    g, i = genuine_impostor(fused, cols)
    out["Fusion"] = {**identification_report(fused, cols), **verification_report(g, i)}
    if keep_scores:
        out["Fusion"]["_scores"] = fused
        out["_split"] = {"train": tr, "test": te, "cols": cols, "models": models}
    return out


def recognition_benchmark(data: FaceSet, n_train=5, n_splits=10, seed0=0, log=print) -> dict:
    keys = ["rank1", "rank5", "eer", "frr_at_far_1pct", "frr_at_far_0.1pct", "far_at_frr_1pct",
            "auc", "d_prime"]
    acc = {m: {k: [] for k in keys} for m in METHODS + ("Fusion",)}
    cmcs = {m: [] for m in acc}
    pca_dims, first = [], None
    for s in range(n_splits):
        t = time.time()
        r = evaluate_split(data, n_train, seed0 + s, keep_scores=(s == 0))
        if s == 0:
            first = r
        for m in acc:
            for k in keys:
                acc[m][k].append(r[m][k])
            cmcs[m].append(r[m]["cmc"])
        pca_dims.append(r["Fisherfaces"]["pca_dim"])
        log(f"  split {s}: " + ", ".join(f"{m} R1={r[m]['rank1']:.3f} EER={r[m]['eer']:.3f}" for m in acc)
            + f"  ({time.time() - t:.1f}s)")
    summary = {m: {k: _ms(v) for k, v in acc[m].items()} for m in acc}
    for m in acc:
        summary[m]["cmc_mean"] = np.mean(cmcs[m], axis=0).tolist()
    summary["Fisherfaces"]["pca_dim_selected"] = pca_dims
    return {"summary": summary, "first_split": first}


def fisher_pca_ablation(data: FaceSet, dims=(40, 60, 80, 100, 120, 160), n_train=5, n_splits=5, seed0=0) -> dict:
    """Test-set ablation (for the README only, not used to choose anything):
    rank-1 of Fisherfaces vs the PCA dimension before LDA (160 = N - c)."""
    res = {}
    for d in dims:
        r1 = []
        for s in range(n_splits):
            tr, te = split_per_subject(data.labels, n_train, seed0 + s)
            yg, yp = data.labels[tr], data.labels[te]
            m = Fisherfaces(pca_components=d).fit(data.images[tr], yg)
            S = subject_scores(m.similarity(m.transform(data.images[te]), m.transform(data.images[tr])), yg)
            r1.append(cmc(S, np.searchsorted(np.unique(yg), yp))[0])
        res[str(d)] = _ms(r1)
    return res


def eigen_components_sweep(data: FaceSet, ks=(5, 10, 20, 30, 50, 80, 120, 160), n_train=5, n_splits=5, seed0=0) -> dict:
    res = {}
    for k in ks:
        r1 = []
        for s in range(n_splits):
            tr, te = split_per_subject(data.labels, n_train, seed0 + s)
            yg, yp = data.labels[tr], data.labels[te]
            m = Eigenfaces(k).fit(data.images[tr])
            S = subject_scores(m.similarity(m.transform(data.images[te]), m.transform(data.images[tr])), yg)
            r1.append(cmc(S, np.searchsorted(np.unique(yg), yp))[0])
        res[str(k)] = _ms(r1)
    return res


def gallery_size_study(data: FaceSet, sizes=(2, 3, 4, 5, 6, 7, 8), n_splits=3, seed0=100, log=print) -> dict:
    res = {m: {} for m in METHODS}
    for n in sizes:
        vals = {m: [] for m in METHODS}
        for s in range(n_splits):
            tr, te = split_per_subject(data.labels, n, seed0 + s)
            yg, yp = data.labels[tr], data.labels[te]
            cols = np.searchsorted(np.unique(yg), yp)
            for name, rec in make_recognisers().items():
                rec.fit(data.images[tr], yg)
                S = subject_scores(rec.similarity(rec.transform(data.images[te]), rec.transform(data.images[tr])), yg)
                vals[name].append(cmc(S, cols)[0])
        for m in METHODS:
            res[m][str(n)] = _ms(vals[m])
        log(f"  {n} gallery images/subject: " + ", ".join(f"{m} {np.mean(vals[m]):.3f}" for m in METHODS))
    return res


def robustness_study(data: FaceSet, n_train=5, n_splits=3, seed0=0, log=print) -> dict:
    """Rank-1 accuracy when the probe images (not the gallery) are perturbed."""
    res = {p: {"levels": list(levels), **{m: [[] for _ in levels] for m in METHODS}}
           for p, (_, levels) in PERTURBATIONS.items()}
    for s in range(n_splits):
        tr, te = split_per_subject(data.labels, n_train, seed0 + s)
        yg, yp = data.labels[tr], data.labels[te]
        cols = np.searchsorted(np.unique(yg), yp)
        for name, rec in make_recognisers().items():
            rec.fit(data.images[tr], yg)
            Fg = rec.transform(data.images[tr])
            for p, (fn, levels) in PERTURBATIONS.items():
                for li, lev in enumerate(levels):
                    rng = np.random.default_rng(1000 * s + li)
                    Xp = fn(data.images[te], lev, rng)
                    S = subject_scores(rec.similarity(rec.transform(Xp), Fg), yg)
                    res[p][name][li].append(cmc(S, cols)[0])
        log(f"  robustness split {s} done")
    for p in res:
        for m in METHODS:
            res[p][m] = [_ms(v) for v in res[p][m]]
    return res


def cancelable_study(data: FaceSet, n_bits=39, n_train=5, n_splits=10, seed0=0,
                     bits_sweep=(8, 16, 24, 32, 39), log=print) -> dict:
    """BioHashing on Fisherface features.

    Scenarios (all on the test probes vs the enrolled gallery):
      * unprotected: cosine similarity on Fisherface features (baseline);
      * stolen key (worst case): the impostor knows the claimed user's key,
        so both sides use the same key - only the face separates users;
      * legitimate keys: every person uses their own secret key; an impostor
        presents their own face with their own key;
      * unlinkability: each subject enrolled in two applications with two
        independent keys (A, B). Mated cross-key scores (same face, key A vs
        key B) are compared with non-mated cross-key scores;
      * revocability: after a leak the subject gets a new key; the leaked old
        template is compared with fresh probes made with the new key.
    """
    out = {k: {"eer": [], "rank1": []} for k in ("unprotected", "stolen_key", "legitimate_keys")}
    unl_auc, unl_mated, unl_non, revoc_accept, revoc_far = [], [], [], [], []
    stolen_thr_accept_genuine = []
    sweep = {str(b): [] for b in bits_sweep}
    first = None
    for s in range(n_splits):
        tr, te = split_per_subject(data.labels, n_train, seed0 + s)
        yg, yp = data.labels[tr], data.labels[te]
        subjects = np.unique(yg)
        cols = np.searchsorted(subjects, yp)
        rec = Fisherfaces().fit(data.images[tr], yg)
        Fg, Fp = rec.transform(data.images[tr]), rec.transform(data.images[te])
        m = min(n_bits, Fg.shape[1])
        rng = np.random.default_rng(10_000 + s)
        keyA = {int(k): int(v) for k, v in zip(subjects, rng.integers(1, 2**31, len(subjects)))}
        keyB = {int(k): int(v) for k, v in zip(subjects, rng.integers(1, 2**31, len(subjects)))}
        keyNew = {int(k): int(v) for k, v in zip(subjects, rng.integers(1, 2**31, len(subjects)))}

        S0 = subject_scores(rec.similarity(Fp, Fg), yg, subjects)
        T = {k: biohash(Fg[yg == k], keyA[k], m) for k in subjects}
        P = {k: biohash(Fp, keyA[k], m) for k in subjects}          # probes under each subject's key
        stolen = np.stack([hamming_similarity(P[k], T[k]).max(axis=1) for k in subjects], axis=1)
        own = np.array([P[yp[i]][i] for i in range(len(yp))])          # each probe with its own key
        legit = np.stack([hamming_similarity(own, T[k]).max(axis=1) for k in subjects], axis=1)
        for name, S in (("unprotected", S0), ("stolen_key", stolen), ("legitimate_keys", legit)):
            out[name]["eer"].append(eer(*genuine_impostor(S, cols))[0])
            out[name]["rank1"].append(cmc(S, cols)[0])

        # unlinkability: probes under key B vs templates under key A
        PB = {k: biohash(Fp, keyB[k], m) for k in subjects}
        cross = np.stack([hamming_similarity(PB[k], T[k]).max(axis=1) for k in subjects], axis=1)
        mated, non = genuine_impostor(cross, cols)
        from .metrics import roc_auc
        unl_auc.append(roc_auc(mated, non))
        unl_mated.append(float(mated.mean()))
        unl_non.append(float(non.mean()))

        # revocability: old (leaked) template vs new-key probes of the same person,
        # at the stolen-key EER threshold of the system
        g_st, i_st = genuine_impostor(stolen, cols)
        _, thr = eer(g_st, i_st)
        PN = np.array([biohash(Fp[i:i + 1], keyNew[yp[i]], m)[0] for i in range(len(yp))])
        old_vs_new = np.array([hamming_similarity(PN[i:i + 1], T[yp[i]]).max() for i in range(len(yp))])
        revoc_accept.append(float((old_vs_new >= thr).mean()))
        revoc_far.append(float((i_st >= thr).mean()))
        stolen_thr_accept_genuine.append(float((g_st >= thr).mean()))

        for b in bits_sweep:
            bb = min(b, Fg.shape[1])
            Tb = {k: biohash(Fg[yg == k], keyA[k], bb) for k in subjects}
            Sb = np.stack([hamming_similarity(biohash(Fp, keyA[k], bb), Tb[k]).max(axis=1) for k in subjects], axis=1)
            sweep[str(b)].append(eer(*genuine_impostor(Sb, cols))[0])

        if s == 0:
            first = {"unprotected": genuine_impostor(S0, cols), "stolen_key": (g_st, i_st),
                     "legitimate_keys": genuine_impostor(legit, cols), "cross_key": (mated, non),
                     "revoked_old_vs_new": old_vs_new, "threshold": thr, "n_bits": m}
        log(f"  cancelable split {s}: stolen EER {out['stolen_key']['eer'][-1]:.3f}, "
            f"legit EER {out['legitimate_keys']['eer'][-1]:.3f}, unlinkability AUC {unl_auc[-1]:.3f}")
    res = {k: {kk: _ms(vv) for kk, vv in v.items()} for k, v in out.items()}
    res["n_bits"] = int(n_bits)
    res["features"] = "Fisherfaces (auto PCA dim) -> BioHash"
    res["unlinkability"] = {"auc_mated_vs_nonmated": _ms(unl_auc), "mean_mated_cross_key": _ms(unl_mated),
                            "mean_nonmated_cross_key": _ms(unl_non)}
    res["revocability"] = {"old_template_accept_rate": _ms(revoc_accept),
                           "impostor_accept_rate_same_threshold": _ms(revoc_far),
                           "genuine_accept_rate_same_threshold": _ms(stolen_thr_accept_genuine)}
    res["bits_sweep_stolen_key_eer"] = {k: _ms(v) for k, v in sweep.items()}
    return {"summary": res, "first_split": first}
