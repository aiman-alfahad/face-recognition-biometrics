#!/usr/bin/env python3
"""Run every experiment on the ORL / AT&T faces and write results/.

    python run_experiment.py            # full run (10 random splits)
    python run_experiment.py --quick    # 2 splits, smaller sweeps
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from facebio import experiments as E
from facebio import plots as P
from facebio.datasets import load_olivetti, split_per_subject
from facebio.metrics import eer
from facebio.models import Eigenfaces, Fisherfaces
from facebio.perturb import gaussian_noise, occlusion, side_light

NAMES = {"rank1": "Rank-1", "rank5": "Rank-5", "eer": "EER", "frr_at_far_1pct": "FRR @ FAR 1%",
         "frr_at_far_0.1pct": "FRR @ FAR 0.1%", "auc": "AUC", "d_prime": "d'"}


def pct(x):
    return f"{x['mean'] * 100:.1f} ± {x['std'] * 100:.1f}"


def table(summary):
    rows = ["| Method | " + " | ".join(NAMES.values()) + " |", "|---|" + "---:|" * len(NAMES)]
    for m in ("Eigenfaces", "Fisherfaces", "LBPH", "Fusion"):
        s = summary[m]
        cells = []
        for k in NAMES:
            if k in ("auc", "d_prime"):
                cells.append(f"{s[k]['mean']:.3f}" if k == "auc" else f"{s[k]['mean']:.2f}")
            else:
                cells.append(pct(s[k]))
        rows.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="cache folder for the dataset (default ~/.cache/facebio)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    n_splits = 2 if a.quick else a.splits
    small = 2 if a.quick else None

    data = load_olivetti(a.data_dir)
    print(f"Loaded {data.name}: {len(data.images)} images, {data.n_subjects} subjects, {data.shape}")

    print("1/5 recognition benchmark (5 train / 5 test per subject)")
    bench = E.recognition_benchmark(data, 5, n_splits)
    print("2/5 sweeps")
    eig_sweep = E.eigen_components_sweep(data, n_splits=small or 5)
    fisher_abl = E.fisher_pca_ablation(data, n_splits=small or 5)
    gallery = E.gallery_size_study(data, n_splits=small or 3)
    print("3/5 robustness")
    rob = E.robustness_study(data, n_splits=small or 3)
    print("4/5 cancelable templates")
    canc = E.cancelable_study(data, n_splits=n_splits)

    print("5/5 figures")
    first = bench["first_split"]
    sc = {m: first[m]["_scores"] for m in ("Eigenfaces", "Fisherfaces", "LBPH", "Fusion")}
    cols = first["_split"]["cols"]
    from facebio.metrics import genuine_impostor
    gi = {m: genuine_impostor(S, cols) for m, S in sc.items()}
    P.plot_samples(data.images, data.labels, fig / "samples.png")
    tr, te = first["_split"]["train"], first["_split"]["test"]
    eig = Eigenfaces(50).fit(data.images[tr])
    fis = first["_split"]["models"]["Fisherfaces"][0]
    P.plot_basis(eig, fis, data.shape, fig / "eigenfaces_fisherfaces.png")
    P.plot_cmc({m: bench["summary"][m]["cmc_mean"] for m in sc}, fig / "cmc.png")
    P.plot_roc_det(gi, fig / "roc_det.png")
    P.plot_score_hists(gi, {m: eer(*v) for m, v in gi.items()}, fig / "score_distributions.png")
    P.plot_sweeps(eig_sweep, fisher_abl, gallery, fig / "sweeps.png")
    P.plot_robustness(rob, fig / "robustness.png")
    im = data.images[te[0]][None]
    rng = np.random.default_rng(0)
    P.plot_perturb_examples(im[0], [("clean", im[0]), ("noise 0.10", gaussian_noise(im, 0.10, rng)[0]),
                                    ("noise 0.30", gaussian_noise(im, 0.30, rng)[0]),
                                    ("occlusion 0.20", occlusion(im, 0.20, rng)[0]),
                                    ("occlusion 0.40", occlusion(im, 0.40, rng)[0]),
                                    ("side light 0.6", side_light(im, 0.6)[0]),
                                    ("side light 0.9", side_light(im, 0.9)[0])],
                            fig / "perturbation_examples.png")
    P.plot_cancelable(canc["first_split"], canc["summary"], fig / "cancelable.png")

    metrics = {
        "dataset": {"name": data.name, "images": int(len(data.images)), "subjects": data.n_subjects,
                    "image_size": list(data.shape), "source": "AT&T Laboratories Cambridge (ORL), 64x64 version"},
        "protocol": {"train_per_subject": 5, "test_per_subject": 5, "random_splits": n_splits,
                     "verification": "each probe vs every enrolled subject; subject score = best match among "
                                     "that subject's 5 gallery images"},
        "config": {"eigenfaces_components": 50, "fisherfaces_pca": "auto (leave-one-out on gallery)",
                   "lbph": "3x3 LBP, uniform (59 bins), 8x8 grid, chi-square", "fusion": "mean of z-scores "
                   "(impostor statistics from gallery vs gallery)", "biohash_bits": canc["summary"]["n_bits"]},
        "recognition": bench["summary"],
        "eigen_components_sweep": eig_sweep,
        "fisher_pca_ablation_test_set": fisher_abl,
        "gallery_size": gallery,
        "robustness": rob,
        "cancelable": canc["summary"],
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))

    cs = canc["summary"]
    md = ["# Results (ORL / AT&T faces, 40 subjects, 5 train / 5 test per subject)", "",
          f"Mean ± std over {n_splits} random splits, in % (AUC and d' are means).", "", table(bench["summary"]), "",
          "## Cancelable templates (BioHash on Fisherface features)", "",
          f"BioHash length: {cs['n_bits']} bits.", "",
          "| Scenario | EER (%) | Rank-1 (%) |", "|---|---:|---:|",
          f"| Unprotected Fisherfaces (cosine) | {pct(cs['unprotected']['eer'])} | {pct(cs['unprotected']['rank1'])} |",
          f"| BioHash, stolen key (worst case) | {pct(cs['stolen_key']['eer'])} | {pct(cs['stolen_key']['rank1'])} |",
          f"| BioHash, each user's own key | {pct(cs['legitimate_keys']['eer'])} | {pct(cs['legitimate_keys']['rank1'])} |",
          "", f"Unlinkability: AUC mated vs non-mated cross-key = {cs['unlinkability']['auc_mated_vs_nonmated']['mean']:.3f} "
              f"(0.5 = indistinguishable); mean similarity same face {cs['unlinkability']['mean_mated_cross_key']['mean']:.3f}, "
              f"different faces {cs['unlinkability']['mean_nonmated_cross_key']['mean']:.3f}.",
          f"Revocability: leaked old template accepted against new-key probes of the same person: "
          f"{pct(cs['revocability']['old_template_accept_rate'])} % (impostor accept rate at the same threshold "
          f"{pct(cs['revocability']['impostor_accept_rate_same_threshold'])} %, genuine "
          f"{pct(cs['revocability']['genuine_accept_rate_same_threshold'])} %).", "",
          "## Robustness (rank-1 %, perturbed probes, mean over splits)", ""]
    for p, r in rob.items():
        md.append(f"**{p}**: levels {r['levels']}")
        md.append("")
        md.append("| Method | " + " | ".join(str(x) for x in r["levels"]) + " |")
        md.append("|---|" + "---:|" * len(r["levels"]))
        for m in ("Eigenfaces", "Fisherfaces", "LBPH"):
            md.append(f"| {m} | " + " | ".join(f"{x['mean'] * 100:.1f}" for x in r[m]) + " |")
        md.append("")
    md += ["## Fisherfaces PCA dimension (test-set ablation, rank-1 %)", "",
           " · ".join(f"{k}: {v['mean'] * 100:.1f}" for k, v in fisher_abl.items()), "",
           f"Auto-selected PCA dimensions per split: {bench['summary']['Fisherfaces']['pca_dim_selected']}", "",
           "## Eigenfaces components (rank-1 %)", "", " · ".join(f"{k}: {v['mean'] * 100:.1f}" for k, v in eig_sweep.items()), "",
           "## Gallery size (rank-1 %)", ""]
    for m, v in gallery.items():
        md.append(f"- {m}: " + " · ".join(f"{k}: {x['mean'] * 100:.1f}" for k, x in v.items()))
    md += ["", f"Runtime: {metrics['runtime_s']} s"]
    (out / "results_table.md").write_text("\n".join(md) + "\n")
    print(f"done in {metrics['runtime_s']} s -> {out}/")


if __name__ == "__main__":
    main()
