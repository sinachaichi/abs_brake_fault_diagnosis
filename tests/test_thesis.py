# -*- coding: utf-8 -*-

"""Run with: nosetests tests"""
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
sys.path.insert(0, ROOT)

from absfault.thesis import data, evaluate, features
from absfault.thesis.ensemble import mode_rows, select_outputs


def test_simulated_data():
    path = os.path.join(ROOT, 'data', 'thesis_simulated.mat')
    X, y, Xt, yt = data.load(path)
    assert X.shape == (490, 10) and Xt.shape == (210, 10)
    assert list(np.bincount(y)) == [70] * 7
    assert list(np.bincount(yt)) == [30] * 7


def test_features_of_sine():
    t = np.arange(16384) / 24000.0
    f = features.extract(np.sin(2 * np.pi * 300 * t))
    assert abs(f['rms'] - np.sqrt(0.5)) < 1e-2
    assert abs(f['kurtosis'] - 1.5) < 1e-2
    assert abs(f['crest_factor'] - np.sqrt(2)) < 1e-2
    assert abs(f['dominant_frequency_1'] - 300) < 6


def test_mode_and_selection():
    votes = [[1, 2, 2], [3, 1, 3], [2, 1, 4]]
    assert list(mode_rows(votes)) == [2, 3, 1]
    picks = select_outputs([0.71, 0.8], 10, np.random.RandomState(0))
    assert [len(p) for p in picks] == [7, 8]


def test_simulated_split_keeps_sessions_apart():
    parts = [(np.random.RandomState(k).randn(14, 12) + 100 * k,
              np.arange(14) % 7) for k in range(10)]
    X, y, Xt, yt = data.split_sessions(parts, 3)
    assert X.shape == (98, 10) and Xt.shape == (42, 10)
    assert not set(np.round(X[:, 0], 6)) & set(np.round(Xt[:, 0], 6))


def test_procedures_on_blobs():
    rng = np.random.RandomState(0)
    centres = 6 * rng.randn(7, 4)
    y, yt = np.arange(210) % 7, np.arange(70) % 7
    X, Xt = centres[y] + rng.randn(210, 4), centres[yt] + rng.randn(70, 4)
    for name in ('thesis', 'holdout', 'boosted'):
        result = getattr(evaluate, 'run_' + name)(
            X, y, Xt, yt, np.random.RandomState(0), 6, 3)
        assert evaluate.efficiency(result['final'], yt) > 0.85


def test_holdout_does_not_use_test_labels():
    rng = np.random.RandomState(0)
    X, Xt = rng.randn(140, 3), rng.randn(70, 3)
    y, yt = np.arange(140) % 7, np.arange(70) % 7
    for name in ('holdout', 'boosted'):
        run = getattr(evaluate, 'run_' + name)
        a, b = [run(X, y, Xt, labels, np.random.RandomState(0), 4, 2)['final']
                for labels in (yt, rng.permutation(yt))]
        assert (a == b).all()
