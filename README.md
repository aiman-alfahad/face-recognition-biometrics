# Face Recognition & Biometric Security: Eigenfaces, Fisherfaces, LBPH and Cancelable Templates

[![tests](https://github.com/aiman-alfahad/face-recognition-biometrics/actions/workflows/tests.yml/badge.svg)](https://github.com/aiman-alfahad/face-recognition-biometrics/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

**[▶ Live demo](https://aiman-alfahad.github.io/face-recognition-biometrics/)**: pick a real face, add noise, occlusion or side light, see who the model thinks it is, move the verification threshold to trade FAR against FRR, and switch to cancelable BioHash templates that can be revoked after a leak. It all runs in your browser.

This is a small, reproducible Python study of **face recognition as a biometric system**, done on the public **ORL / AT&T face database** (40 people × 10 photos). It covers:

* **recognition** with three classic methods written from scratch in NumPy/SciPy: **Eigenfaces** (PCA), **Fisherfaces** (PCA + LDA) and **LBPH** (local binary pattern histograms), plus a score-level **fusion**;
* **biometric evaluation** the way it is reported in the field: identification (rank-1, **CMC**) and verification (genuine/impostor scores, **ROC**, **DET**, **FAR/FRR**, **EER**, FRR at fixed FAR, **d′**);
* **template protection**: **cancelable biometrics with BioHashing**, measured for accuracy, the stolen-key case, **unlinkability** and **revocability**;
* **robustness** of each method to noise, occlusion and directional lighting.

No scikit-learn, OpenCV or deep-learning framework is used, so every step is visible in the code. A full run takes about 15 minutes on 1.5 CPU cores.

## Motivation

My M.Sc. thesis in Networks & Telecommunications (USTO-MB, Oran, Algeria, 2020) was on face identification that holds up against spoofing. This repository covers the other side of the same system: how the recogniser itself is built and evaluated, and how stored face templates can be protected. Its companion project, [face-anti-spoofing](https://github.com/aiman-alfahad/face-anti-spoofing), covers presentation-attack detection. This code is a clean re-implementation of textbook methods, not the thesis code.

## Install as a package

```bash
pip install git+https://github.com/aiman-alfahad/face-recognition-biometrics.git
```

or download the latest version from [Releases](https://github.com/aiman-alfahad/face-recognition-biometrics/releases).

## Data

The **ORL Database of Faces** (AT&T Laboratories Cambridge, 1992–1994) has 10 grey-level images of each of 40 people, with changes in pose, expression, glasses and lighting. We use the common 64×64 version (the MATLAB file published by Sam Roweis). `facebio.datasets.load_olivetti()` downloads it on first use from `https://ndownloader.figshare.com/files/5976027` into `~/.cache/facebio/` (or `$FACEBIO_DATA`), and checks its SHA-256. **The images are not stored in this repository.** The unit tests use a small synthetic fixture and need no network.

![ORL samples](results/figures/samples.png)

**Protocol.** For each person, 5 random photos form the **gallery** (enrolment and training) and the other 5 are **probes**. Everything is repeated over **10 random splits**, and results are reported as mean ± std. Each probe is compared with all 40 enrolled people. A person's score is the best match among their 5 gallery images. Identification ranks the 40 scores. Verification gives 200 genuine and 7,800 impostor comparisons per split.

## Method

| Part | What is implemented | Where |
|---|---|---|
| Eigenfaces | PCA via SVD of the centred gallery, 50 components, cosine similarity | `facebio/models.py` |
| Fisherfaces | PCA, then Fisher LDA (generalised eigenproblem S<sub>b</sub>v = λS<sub>w</sub>v) to c − 1 = 39 dims, cosine similarity. The PCA dimension is chosen **on the gallery only** by leave-one-image-out accuracy (see the ablation below) | `facebio/models.py` |
| LBPH | 3×3 LBP, uniform mapping (59 bins), 8×8 grid of cell histograms (3,776 values), chi-square distance | `facebio/models.py` |
| Fusion | Mean of z-normalised scores. The normalisation statistics come from gallery-vs-gallery impostor scores, so the probes are never used | `facebio/models.py`, `facebio/experiments.py` |
| Metrics | CMC, FAR/FRR at every threshold, EER (interpolated crossing), FRR @ FAR, FAR @ FRR, AUC (Mann–Whitney), d′ | `facebio/metrics.py` |
| BioHashing | Key-seeded Gaussian matrix → modified Gram–Schmidt → projection → sign bits; Hamming similarity | `facebio/cancelable.py` |
| Perturbations | Gaussian noise, random black square occlusion, linear side-light ramp (probes only) | `facebio/perturb.py` |

## Results

All numbers come from `python run_experiment.py`. They are copied from [`results/results_table.md`](results/results_table.md), and every value is also in [`results/metrics.json`](results/metrics.json).

### Recognition and verification (10 random 5/5 splits, %)

| Method | Rank-1 | Rank-5 | EER | FRR @ FAR 1% | FRR @ FAR 0.1% | AUC | d′ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eigenfaces | 87.9 ± 1.8 | 94.8 ± 1.3 | 7.0 ± 0.7 | 19.8 ± 3.4 | 42.2 ± 3.8 | 0.982 | 3.01 |
| Fisherfaces | 96.5 ± 1.2 | 99.2 ± 0.5 | 2.3 ± 0.5 | 3.5 ± 1.4 | 9.8 ± 2.7 | 0.997 | 4.33 |
| LBPH | 96.6 ± 0.7 | 99.6 ± 0.6 | 4.0 ± 0.9 | 6.8 ± 1.7 | 15.2 ± 2.0 | 0.994 | 3.82 |
| **Fusion** | **96.8 ± 1.0** | 99.5 ± 0.6 | **2.1 ± 0.6** | **3.0 ± 0.8** | **7.7 ± 2.0** | **0.998** | **4.65** |

* Fisherfaces and LBPH identify people equally well (about 96.5% rank-1). **Fisherfaces are much better for verification** (EER 2.3% vs 4.0%), because their scores separate genuine and impostor comparisons better (d′ 4.33 vs 3.82).
* Fusing the three methods gives the best verification: EER 2.1%, and at FAR = 0.1% it rejects 7.7% of genuine users, against 9.8% for the best single method.
* Eigenfaces are clearly weaker (EER 7.0%). PCA keeps the directions of largest variance, and in these photos much of that variance is pose and lighting rather than identity.

![CMC](results/figures/cmc.png)
![ROC and DET](results/figures/roc_det.png)
![Score distributions](results/figures/score_distributions.png)

Eigenfaces (top) and Fisherfaces (bottom) of split 0:

![Eigenfaces and Fisherfaces](results/figures/eigenfaces_fisherfaces.png)

### Design choices, checked

![Sweeps](results/figures/sweeps.png)

* **Fisherfaces and the PCA dimension.** The textbook choice is to reduce to N − c = 160 dimensions before LDA. Here that gives only **63.8%** rank-1. With 5 images per person, the within-class scatter is then almost singular and LDA over-fits directions with no within-class variance. Between 40 and 120 dimensions, accuracy is 95.6–96.9%. *(This sweep is a test-set ablation, used only for this explanation.)* The model itself picks the dimension by cross-validation on the gallery. Over the 10 splits it chose 60, 80, 60, 40, 40, 40, 60, 60, 80 and 40.
* **Eigenfaces** saturate after about 30–50 components (85.7% at 30, 86.5% at 50, 87.1% at 160; 5-split means).
* **Enrolment size.** With only 2 photos per person, LBPH is best (86.9% rank-1 vs 78.0% for Fisherfaces). With 6 or more photos, Fisherfaces lead (98.1–99.2%).

### Robustness (rank-1 %, only the probes are perturbed; 3 splits)

![Perturbation examples](results/figures/perturbation_examples.png)
![Robustness](results/figures/robustness.png)

| Perturbation | level | Eigenfaces | Fisherfaces | LBPH |
|---|---|---:|---:|---:|
| none | – | 87.0 | 96.3 | 96.0 |
| Gaussian noise | σ = 0.05 | 87.2 | 96.5 | **7.2** |
| Gaussian noise | σ = 0.30 | 86.3 | 91.7 | 2.5 |
| occlusion | 10% of the face | 48.2 | 40.7 | **96.2** |
| occlusion | 40% of the face | 6.2 | 8.7 | **94.3** |
| side light | 0.6 | 7.3 | 33.2 | **94.8** |
| side light | 0.9 | 4.2 | 11.7 | **83.2** |

The methods fail in opposite ways:

* **Holistic methods (PCA/LDA)** average over the whole face, so pixel noise barely affects them. A black square or a lighting gradient, however, shifts the whole projection: 10% occlusion drops Fisherfaces from 96% to 41%.
* **LBPH** only compares each pixel with its neighbours, inside local cells. It ignores monotonic lighting changes and occlusion of a few cells. It is, however, **very sensitive to pixel noise**: σ = 0.05 (about 13 grey levels) is larger than the neighbour differences in smooth skin regions, so the codes become random and accuracy falls to near chance. The usual remedies are pre-smoothing or noise-tolerant variants such as Local Ternary Patterns (Tan & Triggs, 2010); they are not implemented here.

This complementarity is one reason the fusion helps, and why real systems combine holistic and local features.

### Cancelable templates (BioHash on Fisherface features, 39 bits, 10 splits)

A stored face template is permanent: you cannot change your face the way you change a password. **BioHashing** (Teoh, Ngo & Goh, 2004) stores only a key-dependent bit string. A user-specific secret key generates m random orthonormal directions, the feature vector is projected on them, and only the signs are stored.

| Scenario | EER (%) | Rank-1 (%) |
|---|---:|---:|
| Unprotected Fisherfaces (cosine) | 2.3 ± 0.5 | 96.5 ± 1.2 |
| BioHash, **stolen key** (attacker knows the victim's key) | 4.4 ± 0.7 | 85.6 ± 2.0 |
| BioHash, each user keeps their own key | 3.0 ± 0.5 | 93.7 ± 1.4 |

* **Accuracy cost.** In the honest worst case, where the key is stolen, protection raises the EER from 2.3% to 4.4%. Longer templates cost less: the stolen-key EER falls from 15.9% with 8 bits to 5.2% with 32 bits and 4.4% with 39 bits (right panel below). With per-user secret keys the EER is 3.0%. Papers often report near-zero EER for this scenario, but that only measures the secrecy of the key, not the face.
* **Unlinkability.** The same face was enrolled under two independent keys (two applications) and the cross-key scores were compared with those of different faces. The AUC is **0.499**, and the mean similarity is 0.554 in both cases. An attacker cannot tell whether two templates come from the same person.
* **Revocability.** After a leak, the person gets a new key. The leaked old template is then accepted against their new-key probes in only **1.5 ± 1.1%** of cases at the system threshold. Random impostors are accepted 3.2% of the time and genuine users 94.0%, so the stolen template is no more useful than a random face.

![Cancelable templates](results/figures/cancelable.png)

## Live demo

[`docs/index.html`](docs/index.html) is a single static page (about 820 KB, no external assets) published with GitHub Pages. It embeds the 400 faces at **32×32** and a small model exported by `tools/export_web_model.py`: split seed 0, 40 eigenfaces, Fisherfaces on those 40 components, and a 32-bit BioHash. Every score, histogram, EER and BioHash in the page is computed live in JavaScript.

`node tools/check_web_demo.js` checks the page against Python:

* the PRNG stream (which generates the BioHash keys) is identical;
* for 5 reference probes (clean and perturbed), features and scores match to 1e-15 and BioHash bits are identical;
* over all 200 probes, rank-1 and EER match exactly, for both methods and with and without BioHash. Demo model: Eigenfaces rank-1 86.5%, EER 7.0%; Fisherfaces rank-1 96.0%, EER 2.1%; BioHash (stolen key) EER 9.4% / 4.8%;
* the UI script also runs through every control against a minimal fake DOM.

The demo model is smaller (32×32, 40 PCA components, 32 bits), so its numbers differ slightly from the full experiment above.

## How to run

```bash
git clone https://github.com/aiman-alfahad/face-recognition-biometrics.git
cd face-recognition-biometrics
pip install -r requirements.txt            # numpy, scipy, matplotlib, Pillow

python -m unittest discover tests          # unit tests, offline, a few seconds
python run_experiment.py                   # full run (~15 min) -> results/
python run_experiment.py --quick           # 2 splits, smaller sweeps

python tools/export_web_model.py           # rebuild the demo model inside docs/index.html
node tools/check_web_demo.js               # JS == Python check + UI smoke test
```

Use the library directly:

```python
from facebio import load_olivetti, split_per_subject, Fisherfaces, subject_scores, cmc, eer, genuine_impostor

data = load_olivetti()
tr, te = split_per_subject(data.labels, n_train=5, seed=0)
rec = Fisherfaces().fit(data.images[tr], data.labels[tr])
S = subject_scores(rec.similarity(rec.transform(data.images[te]), rec.transform(data.images[tr])), data.labels[tr])
print("rank-1", cmc(S, data.labels[te])[0], "EER", eer(*genuine_impostor(S, data.labels[te]))[0])
```

## Project layout

```
face-recognition-biometrics/
├── facebio/
│   ├── datasets.py     # ORL download + checksum, splits, synthetic test fixture
│   ├── models.py       # Eigenfaces, Fisherfaces, LBP/LBPH, chi-square, subject scores, z-norm
│   ├── metrics.py      # CMC, FAR/FRR, EER, FRR@FAR, AUC, d'
│   ├── cancelable.py   # mulberry32 PRNG, key matrices, BioHash, Hamming similarity
│   ├── perturb.py      # noise, occlusion, side light
│   ├── experiments.py  # benchmark, sweeps, robustness, cancelable study
│   └── plots.py
├── run_experiment.py   # runs everything -> results/
├── results/            # metrics.json, results_table.md, figures/
├── tests/              # unittest suite (no network)
├── tools/              # export_web_model.py, check_web_demo.js, web_model.json, web_reference.json
└── docs/               # GitHub Pages demo (index.html)
```

## Limitations

* **Small, old, controlled dataset.** ORL has 40 people photographed against a plain background, with mild pose and lighting changes. Scores near 97% here say nothing about performance on unconstrained faces (e.g. LFW, IJB), where these classic methods fail badly.
* **Classic methods, not deep embeddings.** Modern systems use CNN face embeddings (FaceNet, ArcFace). The evaluation and template-protection code here works the same way with such features, but none are included.
* **No face detection or alignment.** The ORL images are already roughly centred.
* **Synthetic perturbations.** The noise, occlusion and lighting changes are simple models, not real capture conditions.
* **Limits of BioHashing.** BioHashing protects templates only while the key is secret. In the stolen-key case, security rests on the face alone, as the table shows. Formal security analysis, such as attacks that invert a BioHash, is out of scope.
* **Small test sets.** Each split has 200 genuine comparisons, so FRR values move in steps of 0.5% and FRR at FAR = 0.1% is only roughly estimated.
* Demo keys are derived from the subject number, so they are public on purpose. A real system would keep keys secret, for example on a token or protected by a password.

## References

1. M. Turk, A. Pentland, "Eigenfaces for recognition," *Journal of Cognitive Neuroscience*, 3(1), 1991.
2. P. Belhumeur, J. Hespanha, D. Kriegman, "Eigenfaces vs. Fisherfaces: recognition using class specific linear projection," *IEEE TPAMI*, 19(7), 1997.
3. T. Ahonen, A. Hadid, M. Pietikäinen, "Face description with local binary patterns: application to face recognition," *IEEE TPAMI*, 28(12), 2006.
4. A. Teoh, D. Ngo, A. Goh, "BioHashing: two factor authentication featuring fingerprint data and tokenised random number," *Pattern Recognition*, 37(11), 2004.
5. N. Ratha, J. Connell, R. Bolle, "Enhancing security and privacy in biometrics-based authentication systems," *IBM Systems Journal*, 40(3), 2001.
6. ISO/IEC 24745:2022, *Biometric information protection*; ISO/IEC 19795-1, *Biometric performance testing and reporting*.
7. X. Tan, B. Triggs, "Enhanced local texture feature sets for face recognition under difficult lighting conditions," *IEEE TIP*, 19(6), 2010.
8. F. Samaria, A. Harter, "Parameterisation of a stochastic model for human face identification," *IEEE Workshop on Applications of Computer Vision*, 1994 (ORL database).

**Dataset credit:** The Database of Faces, AT&T Laboratories Cambridge.

## License

Code: MIT, see [LICENSE](LICENSE). Copyright (c) 2026 Aiman Mohammed Ali Al-Fahad. The ORL face images belong to AT&T Laboratories Cambridge. They are downloaded at run time, and the demo page shows downscaled copies with credit.
