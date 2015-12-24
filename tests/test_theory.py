# -*- coding: utf-8 -*-

"""Run with: nosetests tests"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir))

from absfault import features
from absfault.clustering import fuzzy_c_means, k_means
from absfault.neural import BottleneckMLP, Perceptron
from absfault.preprocess import PCA
from absfault.rbf import RBFNetwork
from absfault.reduction import (KernelPCA, MinMaxScaler, Standardizer,
                                Whitener, scatter_matrices,
                                select_branch_and_bound,
                                select_by_correlation, select_forward,
                                separability)


def blobs(n=30, noise=0.3, seed=0):
    """Three classes that differ in features 0 and 1 only."""
    rng = np.random.RandomState(seed)
    y = np.arange(3 * n) % 3
    X = noise * rng.randn(3 * n, 6)
    X[:, :2] += np.array([[0, 0], [3, 0], [0, 3]])[y]
    return X, y


def test_scaling():
    X = np.random.RandomState(0).randn(50, 4) * [1, 10, 100, 1000]
    Z = MinMaxScaler().fit(X).transform(X)
    assert np.allclose(Z.min(axis=0), -1) and np.allclose(Z.max(axis=0), 1)
    Z = Standardizer().fit(X).transform(X)
    assert np.allclose(Z.mean(axis=0), 0)
    assert np.allclose(Z.std(axis=0, ddof=1), 1)


def test_whitening_gives_unit_covariance():
    rng = np.random.RandomState(0)
    X = np.dot(rng.randn(300, 5), rng.randn(5, 5))
    Z = Whitener().fit(X).transform(X)
    assert np.allclose(np.cov(Z.T), np.eye(5), atol=1e-8)


def test_scatter_matrices_add_up():
    X, y = blobs()
    within, between, mixture = scatter_matrices(X, y)
    assert np.allclose(mixture, np.cov(X.T, bias=1))
    for kind in ('J1', 'J2', 'J3'):
        assert (separability(X[:, :2], y, kind) >
                separability(X[:, 2:4], y, kind))


def test_feature_selection():
    X, y = blobs()
    assert select_forward(X, y, 2) == [0, 1]
    assert select_by_correlation(X, y, 2) == [0, 1]
    assert select_branch_and_bound(X, y, 2) == [0, 1]


def test_branch_and_bound_equals_full_search():
    rng = np.random.RandomState(3)
    y = np.arange(60) % 4
    X = rng.randn(60, 7) + rng.randn(4, 7)[y]
    X = np.dot(X, rng.randn(7, 7))
    best = max(itertools.combinations(range(7), 3),
               key=lambda c: separability(X[:, list(c)], y))
    assert select_branch_and_bound(X, y, 3) == list(best)


def test_linear_kernel_pca_equals_pca():
    X = np.random.RandomState(0).randn(80, 4)
    X = Standardizer().fit(X).transform(X)
    a = KernelPCA(4, kernel='linear').fit(X)
    b = PCA(share=1.0).fit(X)
    Za, Zb = a.transform(X), b.transform(X)
    Za = Za / Za.std(axis=0, ddof=1)
    k = Zb.shape[1]
    assert np.allclose(np.abs(np.sum(Za[:, :k] * Zb, axis=0)) / 79, 1)


def test_kernel_pca_parts_rings():
    rng = np.random.RandomState(0)
    angle, radius = rng.uniform(0, 6.28, 200), np.repeat([1.0, 4.0], 100)
    X = np.array([radius * np.cos(angle), radius * np.sin(angle)]).T
    z = KernelPCA(1, gamma=0.1).fit(X).transform(X)[:, 0]
    assert z[:100].max() < z[100:].min() or z[:100].min() > z[100:].max()


def test_clustering_finds_blobs():
    X, y = blobs()
    truth = np.array([X[y == c].mean(axis=0) for c in range(3)])
    for centres in (k_means(X, 3)[0], fuzzy_c_means(X, 3)[0]):
        gap = ((centres[:, None] - truth[None]) ** 2).sum(axis=2).min(axis=0)
        assert gap.max() < 0.1
    U = fuzzy_c_means(X, 3)[1]
    assert np.allclose(U.sum(axis=0), 1)


def test_rbf_centres():
    X, y = blobs()
    Xt, yt = blobs(seed=1)
    for centres in ('greedy', 'k-means', 'fuzzy'):
        model = RBFNetwork(6, 2.0, centres=centres).fit(X, y)
        assert np.mean(model.predict(Xt) == yt) > 0.95


def test_perceptron_and_bottleneck():
    X, y = blobs()
    Xt, yt = blobs(seed=1)
    assert np.mean(Perceptron().fit(X, y).predict(Xt) == yt) > 0.9
    net = BottleneckMLP(2, 8, seed=0).fit(X, y)
    assert net.transform(Xt).shape == (90, 2)
    assert np.mean(net.predict(Xt) == yt) > 0.95


def test_bottleneck_gradient():
    rng = np.random.RandomState(1)
    net = BottleneckMLP(2, 4, max_epochs=1, seed=0).fit(rng.randn(40, 3),
                                                        np.arange(40) % 3)
    Z, T = net._scale(rng.randn(10, 3)), rng.uniform(-1, 1, (10, 3))
    w, g = net.w_, net._gradient(net.w_, Z, T)
    for i in range(0, len(w), 3):
        step = np.zeros(len(w))
        step[i] = 1e-6
        numeric = (net._error(w + step, Z, T) -
                   net._error(w - step, Z, T)) / 2e-6
        assert abs(numeric - g[i]) < 1e-7


def test_drum_line_finds_slowing_wheel():
    rng = np.random.RandomState(0)
    t = np.arange(256) * features.DRUM_BLOCK / 24000.0
    t = t - t.mean()
    wave = np.cos(2 * np.pi * (7 * t - 8.5 * t ** 2 / 2))
    noise, other = 1 + 0.4 * rng.randn(256).clip(-2, 2), np.ones(256)
    other = other + 0.1 * rng.randn(256)
    assert (features.drum_line(noise + 0.3 * wave, other) >
            features.drum_line(noise, other) + 3)
