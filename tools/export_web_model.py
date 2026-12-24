#!/usr/bin/env python3
"""Build the small model used by the web demo and embed it in docs/index.html.

The demo works on 32x32 versions of the ORL / AT&T faces (2x2 block mean,
rounded to 8 bits) so that all 400 faces fit in the page. It uses the random
split with seed 0 (5 gallery + 5 probe images per subject):

* Eigenfaces: 40 principal components of the 200 gallery images;
* Fisherfaces: LDA (39 dims) on top of the same 40 PCA components;
* BioHash: 32 bits, one secret key per subject.

The basis is stored as float32; every Python reference number written to
tools/web_reference.json is computed with exactly those float32 values, so
tools/check_web_demo.js can compare the page's JavaScript with Python.

    python tools/export_web_model.py
    node tools/check_web_demo.js
"""
from __future__ import annotations

import base64
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from facebio.cancelable import Mulberry32, biohash, hamming_similarity  # noqa: E402
from facebio.datasets import downsample2, load_olivetti, split_per_subject  # noqa: E402
from facebio.metrics import cmc, eer, genuine_impostor  # noqa: E402
from facebio.models import Eigenfaces, Fisherfaces, cosine_similarity, subject_scores  # noqa: E402

K, BITS, SIZE, SEED = 40, 32, 32, 0


def subject_key(s: int, version: int = 0) -> int:
    """Demo keys (public on purpose - a real system keeps them secret)."""
    return (2654435761 * (s + 1) + 97 * version + 12345) % 2147483647


def perturb(x: np.ndarray, p: dict) -> np.ndarray:
    """Mirror of FB.perturb in docs/index.html (one 32x32 image in [0, 1])."""
    x = np.clip(x + p.get("brightness", 0.0), 0, 1)
    s = p.get("side", 0.0)
    if s > 0:
        ramp = np.array([1 - s + s * j / (SIZE - 1) for j in range(SIZE)])
        x = x * ramp[None, :]
    g = Mulberry32(int(p.get("seed", 1)))
    side = int(round(math.sqrt(p.get("occ", 0.0)) * SIZE))
    oy = math.floor(g.random() * (SIZE - side + 1))
    ox = math.floor(g.random() * (SIZE - side + 1))
    if side > 0:
        x = x.copy()
        x[oy:oy + side, ox:ox + side] = 0.0
    sigma = p.get("noise", 0.0)
    if sigma > 0:
        n = np.array([g.gauss() for _ in range(SIZE * SIZE)]).reshape(SIZE, SIZE)
        x = np.clip(x + sigma * n, 0, 1)
    return x


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def main():
    data = load_olivetti()
    u8 = np.rint(downsample2(data.images) * 255).astype(np.uint8)
    imgs = u8.astype(np.float64) / 255.0
    labels = data.labels
    tr, te = split_per_subject(labels, 5, SEED)
    yg, yp = labels[tr], labels[te]
    subjects = np.unique(yg)
    cols = np.searchsorted(subjects, yp)

    eig = Eigenfaces(K).fit(imgs[tr])
    fis = Fisherfaces(pca_components=K).fit(imgs[tr], yg)
    assert np.allclose(np.abs(fis.pca_.components_), np.abs(eig.components_))
    mean32 = eig.mean_.astype(np.float32)
    U32 = eig.components_.astype(np.float32)
    W = fis.W_ * np.sign(np.sum(fis.pca_.components_ * eig.components_, axis=1))[:, None]  # same PCA signs

    mean, U = mean32.astype(np.float64), U32.astype(np.float64)

    def embed(x, method):
        f = (x.reshape(len(x), -1) - mean) @ U.T
        return f if method == "eigen" else f @ W

    ref = {"model": {}, "cases": []}
    for method in ("eigen", "fisher"):
        Fg, Fp = embed(imgs[tr], method), embed(imgs[te], method)
        S = subject_scores(cosine_similarity(Fp, Fg), yg, subjects)
        g, i = genuine_impostor(S, cols)
        e, thr = eer(g, i)
        keys = {int(s): subject_key(int(s)) for s in subjects}
        T = {s: biohash(Fg[yg == s], keys[s], BITS) for s in subjects}
        SB = np.stack([hamming_similarity(biohash(Fp, keys[s], BITS), T[s]).max(axis=1) for s in subjects], axis=1)
        gb, ib = genuine_impostor(SB, cols)
        eb, thrb = eer(gb, ib)
        ref["model"][method] = {"rank1": float(cmc(S, cols)[0]), "eer": e, "eer_threshold": thr,
                                "biohash_rank1": float(cmc(SB, cols)[0]),
                                "biohash_eer": eb, "biohash_eer_threshold": thrb}
        print(f"{method}: rank-1 {cmc(S, cols)[0]:.3f}, EER {e:.4f}; BioHash (stolen-key) EER {eb:.4f}")

    cases = [(int(te[0]), {}), (int(te[37]), {"noise": 0.1, "seed": 7}),
             (int(te[101]), {"occ": 0.2, "seed": 3}), (int(te[150]), {"brightness": 0.15, "side": 0.6, "seed": 5}),
             (int(te[199]), {"noise": 0.2, "occ": 0.1, "brightness": -0.1, "side": 0.3, "seed": 11})]
    for idx, p in cases:
        x = perturb(imgs[idx], p)[None]
        c = {"index": idx, "params": p}
        for method in ("eigen", "fisher"):
            f = embed(x, method)
            Fg = embed(imgs[tr], method)
            s = subject_scores(cosine_similarity(f, Fg), yg, subjects)[0]
            claimed = int(labels[idx])
            bits = biohash(f, subject_key(claimed), BITS)[0]
            c[method] = {"features": f[0].tolist(), "subject_scores": s.tolist(),
                         "top1": int(subjects[np.argmax(s)]), "bits_true_key": "".join(map(str, bits))}
        ref["cases"].append(c)

    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    summary = {m: {k: metrics["recognition"][m][k]["mean"] for k in
                   ("rank1", "rank5", "eer", "frr_at_far_1pct", "auc", "d_prime")}
               for m in ("Eigenfaces", "Fisherfaces", "LBPH", "Fusion")}
    for m in summary:
        summary[m]["rank1_std"] = metrics["recognition"][m]["rank1"]["std"]
        summary[m]["eer_std"] = metrics["recognition"][m]["eer"]["std"]
    cs = metrics["cancelable"]
    summary["cancelable"] = {"bits": cs["n_bits"], "unprotected_eer": cs["unprotected"]["eer"]["mean"],
                             "stolen_eer": cs["stolen_key"]["eer"]["mean"],
                             "legit_eer": cs["legitimate_keys"]["eer"]["mean"],
                             "unlink_auc": cs["unlinkability"]["auc_mated_vs_nonmated"]["mean"],
                             "revoc_accept": cs["revocability"]["old_template_accept_rate"]["mean"]}
    summary["splits"] = metrics["protocol"]["random_splits"]

    model = {"size": SIZE, "k": K, "bits": BITS, "seed": SEED, "n_subjects": int(len(subjects)),
             "labels": labels.tolist(), "train": tr.tolist(), "test": te.tolist(),
             "faces_u8": b64(u8.reshape(len(u8), -1)), "mean_f32": b64(mean32), "basis_f32": b64(U32),
             "fisher_W": [[float(v) for v in row] for row in W], "python": ref["model"], "results": summary}
    (ROOT / "tools" / "web_model.json").write_text(json.dumps({k: v for k, v in model.items()
                                                                if k not in ("faces_u8", "basis_f32")}, indent=1))
    (ROOT / "tools" / "web_reference.json").write_text(json.dumps(ref))
    js = "const FB_MODEL = " + json.dumps(model, separators=(",", ":")) + ";"
    html_path = ROOT / "docs" / "index.html"
    html = html_path.read_text()
    new, n = re.subn(r'(<script id="fb-data">)[\s\S]*?(</script>)', lambda m: m.group(1) + js + m.group(2), html)
    if n != 1:
        raise SystemExit("docs/index.html: <script id=\"fb-data\"> block not found")
    html_path.write_text(new)
    print(f"embedded model in {html_path} ({len(new) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
