"""Unit tests for the statistical parts of AVID-FL: the attacker-robust conformal
p-values, the betting wealth, and the choice of each device's reference history.

Run from the repository folder with:
    python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detectors import EValueDetector, NoBettingDetector, Wealth, conformal_pvalues  # noqa: E402


class ZeroRNG:
    """Stand-in random generator whose uniform draws are all 0, so p-values are deterministic."""

    def uniform(self, size=None):
        return np.zeros(size)


class TestConformalPValues(unittest.TestCase):

    def test_range_and_shape(self):
        rng = np.random.default_rng(0)
        p = conformal_pvalues(rng.normal(size=30), rng, f=9)
        self.assertEqual(p.shape, (30,))
        self.assertTrue(np.all((p >= 0) & (p <= 1)))

    def test_larger_score_gives_smaller_p(self):
        s = np.arange(10.0)                     # device 9 is the most unusual
        p = conformal_pvalues(s, ZeroRNG(), f=0)
        self.assertTrue(np.all(np.diff(p) < 0))
        self.assertEqual(p[-1], 0.0)            # nothing is more unusual than the largest score

    def test_uniform_when_all_devices_honest(self):
        # f = 0 and exchangeable scores: P(p <= b) = b.
        rng = np.random.default_rng(1)
        P = np.concatenate([conformal_pvalues(rng.normal(size=30), rng, f=0) for _ in range(4000)])
        for b in (0.05, 0.1, 0.2, 0.5):
            self.assertAlmostEqual(np.mean(P <= b), b, delta=0.01)

    def test_super_uniform_with_attackers_below_honest_devices(self):
        # 9 attackers place themselves below every honest device (they look extra normal,
        # as ALIE does). With f = 9, honest p-values must still satisfy P(p <= b) <= b.
        rng = np.random.default_rng(2)
        n_honest, f = 21, 9
        P = []
        for _ in range(4000):
            s = np.concatenate([rng.normal(size=n_honest), np.full(f, -1e9)])
            P.append(conformal_pvalues(s, rng, f=f)[:n_honest])
        P = np.concatenate(P)
        for b in (0.05, 0.1, 0.2, 0.5):
            self.assertLessEqual(np.mean(P <= b), b + 0.01)

    def test_without_attacker_bound_the_same_case_is_not_valid(self):
        # The same situation with f = 0 gives honest p-values that are too small:
        # this is why the denominator is n - f.
        rng = np.random.default_rng(3)
        n_honest, f = 21, 9
        P = np.concatenate([conformal_pvalues(np.concatenate([rng.normal(size=n_honest), np.full(f, -1e9)]),
                                              rng, f=0)[:n_honest] for _ in range(4000)])
        self.assertGreater(np.mean(P <= 0.1), 0.1 + 0.02)


class TestWealth(unittest.TestCase):

    def test_starts_at_one(self):
        self.assertEqual(Wealth()[7], 1.0)

    def test_grid_has_twelve_strategies(self):
        w = Wealth()
        self.assertEqual(len(w.lam), 12)
        self.assertEqual(set(np.round(w.lam, 2)), {0.25, 0.5, 0.75})
        self.assertEqual(set(np.round(w.b, 2)), {0.1, 0.2, 0.3, 0.5})

    def test_one_bet_matches_formula(self):
        w = Wealth()
        p = 0.15
        w.bet(0, p)
        expected = np.mean(1 - w.lam + w.lam * (p <= w.b) / w.b)
        self.assertAlmostEqual(w[0], expected, places=12)

    def test_wealth_falls_when_nothing_is_unusual(self):
        w = Wealth()
        for _ in range(10):
            w.bet(0, 1.0)                        # p = 1: never in the unusual fraction
        self.assertAlmostEqual(w[0], np.mean((1 - w.lam) ** 10), places=12)
        self.assertLess(w[0], 1.0)

    def test_wealth_grows_when_always_unusual(self):
        w = Wealth()
        for _ in range(10):
            w.bet(0, 0.01)
        self.assertGreater(w[0], 600)            # passes the family-wise threshold N / alpha

    def test_honest_devices_rarely_reach_threshold(self):
        # Uniform p-values (an honest device): by Ville's inequality the chance that the
        # wealth EVER reaches 1/alpha over 100 rounds is at most alpha.
        rng = np.random.default_rng(4)
        alpha, n_dev, rounds = 0.05, 3000, 100
        w = Wealth()
        ever = np.zeros(n_dev, bool)
        for _ in range(rounds):
            p = rng.uniform(size=n_dev)
            for k in range(n_dev):
                w.bet(k, p[k])
                ever[k] |= w[k] >= 1 / alpha
        self.assertLessEqual(ever.mean(), alpha + 0.01)


class TestReferenceHistory(unittest.TestCase):

    def setUp(self):
        self.det = EValueDetector(layer_sizes=[4, 2])   # W = 20, lag = 20, 5 warm-up rounds
        self.h = list(range(100))                       # stands for one profile per round

    def ref(self, rounds):
        return list(self.det._ref(self.h[:rounds]))

    def test_fixed_honest_reference_early_on(self):
        # Until round 25 the reference is the first 5 profiles (rounds 0-4).
        for rounds in (5, 10, 24, 25):
            self.assertEqual(self.ref(rounds), [0, 1, 2, 3, 4])

    def test_attack_rounds_enter_only_after_the_lag(self):
        # At round 26 the moving window starts and round 5 is its last element.
        self.assertEqual(self.ref(26), [0, 1, 2, 3, 4, 5])

    def test_moving_window_later(self):
        # At round 60 the reference is rounds 20-39: 20 rounds, ending 20 rounds ago.
        self.assertEqual(self.ref(60), list(range(20, 40)))

    def test_memory_is_bounded(self):
        rng = np.random.default_rng(5)
        ids = list(range(12))
        for t in range(100):
            self.det.step(t, ids, rng.normal(size=(12, 6)))
        self.assertTrue(all(len(h) == self.det.window + self.det.lag for h in self.det.hist.values()))
        self.assertEqual(self.det.history, {})          # evidence is kept only when asked for

    def test_no_scores_before_warmup(self):
        rng = np.random.default_rng(6)
        ids = list(range(12))
        for t in range(6):
            self.det.step(t, ids, rng.normal(size=(12, 6)))
            scored = np.isfinite(self.det.last["p"]).all()
            self.assertEqual(scored, t >= 5, f"round {t}")


class TestNoBetting(unittest.TestCase):

    def test_accuses_only_when_p_is_below_alpha_over_n(self):
        det = NoBettingDetector(familywise_n=30, layer_sizes=[4, 2])   # threshold N / alpha = 600
        self.assertLess(det._update(0, 0.002), det.thr)                # 0.002 > alpha / N
        self.assertGreaterEqual(det._update(1, 0.001), det.thr)        # 0.001 < alpha / N
        det._update(1, 0.9)
        self.assertLess(det.evidence(1), det.thr)                      # no memory of earlier rounds


if __name__ == "__main__":
    unittest.main()
