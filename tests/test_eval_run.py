# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import numpy as np

from dexterite_inference.evaluation.run import Ranked, fit_temperature, metrics, rank, softmax


def test_rank_matches_full_sort() -> None:
    rng = np.random.default_rng(0)
    cosines = rng.normal(size=(600, 50)).astype(np.float32) * 0.1
    ranked = rank(cosines, logit_scale=100.0, temperature=1.0, chunk=128)
    full = softmax(100.0 * cosines)
    expected = np.argsort(-full, axis=1)[:, :5]
    np.testing.assert_array_equal(ranked.top5, expected)
    np.testing.assert_allclose(ranked.scores5, np.take_along_axis(full, expected, 1), rtol=1e-5)


def test_fit_temperature_recovers_generating_temperature() -> None:
    rng = np.random.default_rng(1)
    n, k, scale, true_t = 3000, 20, 100.0, 2.5
    cosines = rng.normal(size=(n, k)) * 0.05
    probabilities = softmax((scale / true_t) * cosines)
    labels = np.array([rng.choice(k, p=p) for p in probabilities])
    labels[:50] = -1  # out-of-reference photos are ignored by the fit
    assert abs(fit_temperature(cosines, labels, scale) - true_t) / true_t < 0.1


def test_metrics_counts_out_of_reference_as_misses_and_bands() -> None:
    top5 = np.array([[0, 1, 2, 3, 4], [1, 0, 2, 3, 4], [2, 1, 0, 3, 4], [0, 1, 2, 3, 4]])
    scores = np.array(
        [
            [0.90, 0.05, 0.02, 0.02, 0.01],  # high, correct
            [0.50, 0.30, 0.10, 0.05, 0.05],  # medium, true label 2nd
            [0.20, 0.20, 0.20, 0.20, 0.20],  # low, true label 3rd
            [0.85, 0.10, 0.03, 0.01, 0.01],  # high, species not in the reference set
        ]
    )
    labels = np.array([0, 0, 0, -1])
    m = metrics(Ranked(top5, scores), labels)
    assert m["top1"] == 0.25 and m["top3"] == 0.75 and m["top5"] == 0.75
    assert m["in_reference"] == 0.75
    assert m["high_share"] == 0.5 and m["high_top1"] == 0.5
    assert m["medium_share"] == 0.25 and m["medium_top3"] == 1.0
    assert m["low_share"] == 0.25 and m["low_top5"] == 1.0


def test_weighted_metrics_follow_observation_frequency() -> None:
    top5 = np.array([[0, 1, 2, 3, 4], [1, 0, 2, 3, 4]])
    scores = np.full((2, 5), 0.2)
    labels = np.array([0, 0])  # first photo right, second wrong
    m = metrics(Ranked(top5, scores), labels, np.array([9.0, 1.0]))
    assert m["top1"] == 0.5
    assert m["top1_weighted"] == 0.9
    assert m["top5_weighted"] == 1.0
