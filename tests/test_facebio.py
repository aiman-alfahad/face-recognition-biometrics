"""Unit tests (no network: they use a small synthetic face fixture)."""
import unittest

import numpy as np

from facebio import cancelable as C
from facebio import metrics as M
from facebio import models
from facebio.datasets import downsample2, split_per_subject, synthetic_faces
from facebio.perturb import gaussian_noise, occlusion, side_light


class TestData(unittest.TestCase):
    def test_synthetic_shape_and_range(self):
        d = synthetic_faces(5, 4, 24)
        self.assertEqual(d.images.shape, (20, 24, 24))
        self.assertEqual(d.n_subjects, 5)
        self.assertGreaterEqual(d.images.min(), 0)
        self.assertLessEqual(d.images.max(), 1)

    def test_split_is_disjoint_and_per_subject(self):
        labels = np.repeat(np.arange(6), 10)
        tr, te = split_per_subject(labels, 4, seed=3)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(len(tr) + len(te), 60)
        self.assertTrue(np.all(np.bincount(labels[tr]) == 4))
        tr2, _ = split_per_subject(labels, 4, seed=3)
        np.testing.assert_array_equal(tr, tr2)

    def test_downsample(self):
        x = np.arange(16, dtype=float).reshape(1, 4, 4)
        np.testing.assert_allclose(downsample2(x)[0], [[2.5, 4.5], [10.5, 12.5]])


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = synthetic_faces(8, 8, 24, seed=1)
        cls.tr, cls.te = split_per_subject(cls.d.labels, 4, seed=0)

    def _rank1(self, rec):
        d, tr, te = self.d, self.tr, self.te
        rec.fit(d.images[tr], d.labels[tr])
        S = models.subject_scores(rec.similarity(rec.transform(d.images[te]), rec.transform(d.images[tr])),
                                  d.labels[tr])
        return M.cmc(S, d.labels[te])[0]

    def test_eigenfaces_orthonormal_and_accurate(self):
        rec = models.Eigenfaces(10).fit(self.d.images[self.tr])
        V = rec.components_
        np.testing.assert_allclose(V @ V.T, np.eye(10), atol=1e-10)
        self.assertGreaterEqual(self._rank1(models.Eigenfaces(10)), 0.9)

    def test_eigenfaces_reconstruction_full_rank(self):
        X = self.d.images[self.tr]
        rec = models.Eigenfaces(len(X)).fit(X)
        R = rec.reconstruct(rec.transform(X)).reshape(X.shape)
        np.testing.assert_allclose(R, X, atol=1e-8)

    def test_fisherfaces(self):
        rec = models.Fisherfaces(pca_components=16)
        self.assertGreaterEqual(self._rank1(rec), 0.9)
        self.assertEqual(rec.W_.shape[1], 7)  # c - 1
        auto = models.Fisherfaces()
        auto.candidates = (8, 12, 16)
        self._rank1(auto)
        self.assertIn(auto.pca_dim_, (8, 12, 16))

    def test_lbp_codes_and_histogram(self):
        img = np.array([[5, 9, 1], [4, 6, 7], [2, 3, 6]], float)
        # neighbours clockwise from top-left: 5 9 1 7 6 3 2 4 vs centre 6
        expect = sum(int(v >= 6) << b for b, v in enumerate([5, 9, 1, 7, 6, 3, 2, 4]))
        self.assertEqual(models.lbp_codes(img)[0, 0], expect)
        h = models.lbp_histogram(self.d.images[0], grid=4)
        self.assertEqual(h.shape, (4 * 4 * 59,))
        np.testing.assert_allclose(h.reshape(16, 59).sum(1), 1)
        self.assertEqual(int((models._UNIFORM < 58).sum()), 58)

    def test_lbph_and_chi2(self):
        a = np.array([[0.5, 0.5, 0.0]])
        b = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])
        M_chi = models.chi2_distance(a, b)
        np.testing.assert_allclose(M_chi, [[0.0, 1.0]])
        self.assertTrue(np.all(M_chi >= 0))
        self.assertGreaterEqual(self._rank1(models.LBPH(grid=4)), 0.9)


class TestMetrics(unittest.TestCase):
    def test_cmc(self):
        S = np.array([[0.9, 0.1, 0.0], [0.2, 0.5, 0.6], [0.1, 0.2, 0.3]])
        c = M.cmc(S, np.array([0, 1, 2]))
        np.testing.assert_allclose(c, [2 / 3, 1, 1])

    def test_genuine_impostor(self):
        S = np.arange(6.0).reshape(2, 3)
        g, i = M.genuine_impostor(S, np.array([1, 2]))
        np.testing.assert_array_equal(g, [1, 5])
        np.testing.assert_array_equal(sorted(i), [0, 2, 3, 4])

    def test_eer_separable_and_symmetric(self):
        e, thr = M.eer([0.8, 0.9, 1.0], [0.1, 0.2, 0.3])
        self.assertEqual(e, 0.0)
        self.assertTrue(0.3 < thr <= 0.8)
        rng = np.random.default_rng(0)
        g, i = rng.normal(2, 1, 20000), rng.normal(0, 1, 20000)
        e, _ = M.eer(g, i)
        # two unit Gaussians 2 apart: EER = Phi(-1) = 0.1587
        self.assertAlmostEqual(e, 0.1587, delta=0.006)
        self.assertAlmostEqual(M.d_prime(g, i), 2.0, delta=0.05)
        self.assertAlmostEqual(M.roc_auc(g, i), 0.9214, delta=0.006)

    def test_far_frr_monotone(self):
        rng = np.random.default_rng(1)
        t, far, frr = M.far_frr(rng.normal(1, 1, 300), rng.normal(0, 1, 900))
        self.assertTrue(np.all(np.diff(far) <= 0) and np.all(np.diff(frr) >= 0))
        self.assertEqual(far[-1], 0.0)
        self.assertEqual(frr[0], 0.0)

    def test_frr_at_far(self):
        g, i = np.array([0.5, 0.6, 0.7, 0.8]), np.array([0.1, 0.2, 0.55, 0.3])
        self.assertEqual(M.frr_at_far(g, i, 0.0), 0.25)  # threshold above 0.55 rejects 0.5


class TestCancelable(unittest.TestCase):
    def test_mulberry32_matches_javascript(self):
        g = C.Mulberry32(12345)
        got = [g.random() for _ in range(4)]
        js = [0.97972826776094735, 0.30675226449966431, 0.48420542152598500, 0.81793441250920296]
        np.testing.assert_allclose(got, js, rtol=0, atol=1e-16)

    def test_key_matrix_orthonormal_and_key_dependent(self):
        R = C.key_matrix(7, 20, 12)
        np.testing.assert_allclose(R.T @ R, np.eye(12), atol=1e-12)
        np.testing.assert_array_equal(R, C.key_matrix(7, 20, 12))
        self.assertGreater(np.abs(R - C.key_matrix(8, 20, 12)).max(), 0.1)
        with self.assertRaises(ValueError):
            C.key_matrix(1, 4, 5)

    def test_biohash_properties(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(1, 32))
        b1 = C.biohash(x, 11, 32)
        self.assertEqual(b1.shape, (1, 32))
        self.assertEqual(C.hamming_similarity(b1, b1)[0, 0], 1.0)
        noisy = C.biohash(x + 0.05 * rng.normal(size=x.shape), 11, 32)
        self.assertGreater(C.hamming_similarity(b1, noisy)[0, 0], 0.8)
        # same face, other key -> close to a random string (~0.5)
        sims = [C.hamming_similarity(b1, C.biohash(x, k, 32))[0, 0] for k in range(100, 160)]
        self.assertAlmostEqual(float(np.mean(sims)), 0.5, delta=0.08)

    def test_cancelable_matcher(self):
        d = synthetic_faces(6, 6, 24, seed=2)
        tr, te = split_per_subject(d.labels, 3, 0)
        rec = models.Fisherfaces(pca_components=10).fit(d.images[tr], d.labels[tr])
        keys = {s: 100 + s for s in range(6)}
        m = C.CancelableMatcher(m=5).enrol(rec.transform(d.images[tr]), d.labels[tr], keys)
        S = m.scores(rec.transform(d.images[te]), lambda s: keys[s])
        self.assertEqual(S.shape, (len(te), 6))
        self.assertGreater(M.cmc(S, d.labels[te])[0], 0.5)


class TestPerturb(unittest.TestCase):
    def test_perturbations(self):
        rng = np.random.default_rng(0)
        x = np.full((2, 20, 20), 0.5)
        self.assertTrue(np.array_equal(gaussian_noise(x, 0.0, rng), x))
        o = occlusion(x, 0.25, rng)
        self.assertEqual(int((o == 0).sum(axis=(1, 2))[0]), 100)
        s = side_light(x, 0.6)
        self.assertAlmostEqual(s[0, 0, 0], 0.2)
        self.assertAlmostEqual(s[0, 0, -1], 0.5)


if __name__ == "__main__":
    unittest.main()
