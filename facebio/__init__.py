"""facebio - classic face recognition and biometric template protection.

Modules: datasets (ORL/AT&T loader with checksum, synthetic test fixture),
models (Eigenfaces, Fisherfaces, LBPH), metrics (CMC, ROC/DET, FAR/FRR, EER,
d'), cancelable (BioHashing with key-derived orthonormal projections),
perturb (noise, occlusion, side light), experiments, plots.
"""
from .cancelable import Mulberry32, biohash, hamming_similarity, key_matrix
from .datasets import FaceSet, load_olivetti, split_per_subject, synthetic_faces
from .metrics import (cmc, d_prime, eer, far_frr, frr_at_far, genuine_impostor, identification_report,
                      roc_auc, verification_report)
from .models import LBPH, Eigenfaces, Fisherfaces, cosine_similarity, lbp_histogram, subject_scores

__version__ = "1.0.0"
__all__ = [
    "FaceSet", "load_olivetti", "synthetic_faces", "split_per_subject",
    "Eigenfaces", "Fisherfaces", "LBPH", "lbp_histogram", "cosine_similarity", "subject_scores",
    "cmc", "genuine_impostor", "far_frr", "eer", "frr_at_far", "roc_auc", "d_prime",
    "verification_report", "identification_report",
    "Mulberry32", "key_matrix", "biohash", "hamming_similarity",
]
