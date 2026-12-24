# Results (ORL / AT&T faces, 40 subjects, 5 train / 5 test per subject)

Mean ± std over 10 random splits, in % (AUC and d' are means).

| Method | Rank-1 | Rank-5 | EER | FRR @ FAR 1% | FRR @ FAR 0.1% | AUC | d' |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eigenfaces | 87.9 ± 1.8 | 94.8 ± 1.3 | 7.0 ± 0.7 | 19.8 ± 3.4 | 42.2 ± 3.8 | 0.982 | 3.01 |
| Fisherfaces | 96.5 ± 1.2 | 99.2 ± 0.5 | 2.3 ± 0.5 | 3.5 ± 1.4 | 9.8 ± 2.7 | 0.997 | 4.33 |
| LBPH | 96.6 ± 0.7 | 99.6 ± 0.6 | 4.0 ± 0.9 | 6.8 ± 1.7 | 15.2 ± 2.0 | 0.994 | 3.82 |
| Fusion | 96.8 ± 1.0 | 99.5 ± 0.6 | 2.1 ± 0.6 | 3.0 ± 0.8 | 7.7 ± 2.0 | 0.998 | 4.65 |

## Cancelable templates (BioHash on Fisherface features)

BioHash length: 39 bits.

| Scenario | EER (%) | Rank-1 (%) |
|---|---:|---:|
| Unprotected Fisherfaces (cosine) | 2.3 ± 0.5 | 96.5 ± 1.2 |
| BioHash, stolen key (worst case) | 4.4 ± 0.7 | 85.6 ± 2.0 |
| BioHash, each user's own key | 3.0 ± 0.5 | 93.7 ± 1.4 |

Unlinkability: AUC mated vs non-mated cross-key = 0.499 (0.5 = indistinguishable); mean similarity same face 0.554, different faces 0.554.
Revocability: leaked old template accepted against new-key probes of the same person: 1.5 ± 1.1 % (impostor accept rate at the same threshold 3.2 ± 1.2 %, genuine 94.0 ± 0.9 %).

## Robustness (rank-1 %, perturbed probes, mean over splits)

**noise**: levels [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]

| Method | 0.0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---:|---:|---:|---:|---:|---:|
| Eigenfaces | 87.0 | 87.2 | 86.8 | 87.2 | 85.8 | 86.3 |
| Fisherfaces | 96.3 | 96.5 | 95.8 | 96.2 | 96.0 | 91.7 |
| LBPH | 96.0 | 7.2 | 2.8 | 2.5 | 2.5 | 2.5 |

**occlusion**: levels [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]

| Method | 0.0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---:|---:|---:|---:|---:|---:|
| Eigenfaces | 87.0 | 75.3 | 48.2 | 15.2 | 8.5 | 6.2 |
| Fisherfaces | 96.3 | 65.2 | 40.7 | 19.0 | 12.2 | 8.7 |
| LBPH | 96.0 | 95.8 | 96.2 | 95.5 | 94.7 | 94.3 |

**side_light**: levels [0.0, 0.2, 0.4, 0.6, 0.8, 0.9]

| Method | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| Eigenfaces | 87.0 | 68.8 | 15.7 | 7.3 | 4.3 | 4.2 |
| Fisherfaces | 96.3 | 94.3 | 67.8 | 33.2 | 16.0 | 11.7 |
| LBPH | 96.0 | 95.8 | 96.2 | 94.8 | 90.8 | 83.2 |

## Fisherfaces PCA dimension (test-set ablation, rank-1 %)

40: 95.8 · 60: 96.9 · 80: 96.0 · 100: 95.9 · 120: 95.6 · 160: 63.8

Auto-selected PCA dimensions per split: [60, 80, 60, 40, 40, 40, 60, 60, 80, 40]

## Eigenfaces components (rank-1 %)

5: 59.6 · 10: 78.4 · 20: 84.7 · 30: 85.7 · 50: 86.5 · 80: 86.9 · 120: 86.9 · 160: 87.1

## Gallery size (rank-1 %)

- Eigenfaces: 2: 69.4 · 3: 76.1 · 4: 82.1 · 5: 85.8 · 6: 90.4 · 7: 90.8 · 8: 91.2
- Fisherfaces: 2: 78.0 · 3: 86.4 · 4: 91.7 · 5: 95.7 · 6: 98.1 · 7: 98.9 · 8: 99.2
- LBPH: 2: 86.9 · 3: 90.5 · 4: 94.6 · 5: 94.7 · 6: 97.5 · 7: 97.8 · 8: 97.9

Runtime: 873.9 s
