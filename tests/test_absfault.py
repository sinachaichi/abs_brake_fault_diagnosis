# -*- coding: utf-8 -*-

"""Run with: nosetests tests"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir))

from absfault import dataset, features, simulate
from absfault.denoise import denoise
from absfault.ensemble import EnsembleClassifier, group_folds
from absfault.mlp import MLP
from absfault.preprocess import PCA


def stop(fault, severity, seed=0):
    rng = np.random.RandomState(seed)
    session = simulate.make_session(rng)
    return simulate.simulate_stop(session, fault, severity, rng)


def test_healthy_stop_is_physical():
    h = stop(simulate.HEALTHY, 0.0)
    assert (np.diff(h['speed']) <= 0).all()
    deceleration = (h['speed'][200] - h['speed'][1500]) / (1300 * simulate.DT)
    assert 5.0 < deceleration < 0.95 * simulate.GRAVITY
    assert (h['omega'] * simulate.RADIUS <= h['speed'] * 1.05 + 0.1).all()
    # The controller cycles and the wheel does not stay locked.
    assert len(h['events']) >= 4
    moving = h['speed'] > 3
    assert np.mean(h['omega'][moving] < 1) < 0.05


def test_air_slows_pressure_build_up():
    healthy, air = stop(simulate.HEALTHY, 0.0), stop(simulate.AIR, 1.0)
    level = 3e6
    assert (np.argmax(air['pressure'] > level) >
            2 * np.argmax(healthy['pressure'] > level))


def test_resonator_has_unit_rms():
    noise = np.random.RandomState(0).randn(200000)
    for frequency, damping in simulate.MODES.values():
        rms = simulate.resonate(noise, frequency, damping).std()
        assert abs(rms - 1) < 0.1


def test_generation_is_repeatable():
    a = [x for x, _, _ in simulate.generate_session(0, 1, seed=3)]
    b = [x for x, _, _ in simulate.generate_session(0, 1, seed=3)]
    assert len(a) == 7
    assert all(len(x) == simulate.N_SAMPLES for x in a)
    assert all((p == q).all() for p, q in zip(a, b))


def test_features_ignore_sensor_offset():
    x = simulate.generate_session(0, 1)[0][0]
    a = np.array(list(features.extract(x).values()))
    b = np.array(list(features.extract(x + 0.5).values()))
    assert np.isfinite(a).all()
    assert np.allclose(a, b, atol=1e-6)


def test_denoise_removes_noise():
    rng = np.random.RandomState(0)
    clean = np.sin(2 * np.pi * 200 * np.arange(16384) / 24000.0)
    noisy = clean + 0.1 * rng.randn(len(clean))
    result, noise = denoise(noisy)
    assert np.allclose(result + noise, noisy)
    assert np.std(result - clean) < 0.7 * np.std(noisy - clean)


def test_pca_whitens():
    rng = np.random.RandomState(0)
    X = np.dot(rng.randn(300, 5), rng.randn(5, 5))
    Z = PCA(share=0.99).fit(X).transform(X)
    assert np.allclose(np.cov(Z.T), np.eye(Z.shape[1]), atol=1e-8)


def test_mlp_gradient():
    rng = np.random.RandomState(1)
    net = MLP(4, max_epochs=1, seed=0).fit(rng.randn(40, 3),
                                           np.arange(40) % 7)
    Z, T = net._scale(rng.randn(10, 3)), rng.uniform(-1, 1, (10, 7))
    w, g = net.w_, net._gradient(net.w_, Z, T)
    for i in range(0, len(w), 5):
        step = np.zeros(len(w))
        step[i] = 1e-6
        numeric = (net._error(w + step, Z, T) -
                   net._error(w - step, Z, T)) / 2e-6
        assert abs(numeric - g[i]) < 1e-7


def test_folds_never_share_a_session():
    groups = np.repeat(np.arange(11), 6)
    seen = []
    for train, test in group_folds(groups, 4, np.random.RandomState(0)):
        assert not set(groups[train]) & set(groups[test])
        seen.extend(test)
    assert sorted(seen) == list(range(len(groups)))


def test_shuffled_labels_give_chance_level():
    # A leak between training and test would lift this above 1 / 7.
    table = dataset.build(n_sessions=8, n_records=3)
    rng = np.random.RandomState(0)
    y = rng.permutation(table['y'])
    train = table['groups'] < 5
    model = EnsembleClassifier(n_folds=3, n_trees=20)
    model.fit(table['X'][train], y[train], table['groups'][train])
    accuracy = np.mean(model.predict(table['X'][~train]) == y[~train])
    assert accuracy < 0.35


def test_baseline_is_healthy_and_separate():
    baseline = simulate.generate_baseline(0, 2)
    session = [x for x, _, _ in simulate.generate_session(0, 2)]
    assert all(not np.array_equal(a, b) for a in baseline for b in session)
    # Same rig: the caliper mode is at the same frequency.
    a, b = [features.modal(x - x.mean())['centre_caliper']
            for x in (baseline[0], session[0])]
    assert abs(a - b) < 30


def test_revolution_line_finds_slowing_wheel():
    rng = np.random.RandomState(0)
    t = np.arange(128) * features.BLOCK / 24000.0
    t = t - t.mean()
    wave = np.cos(2 * np.pi * (7 * t - 8.5 * t ** 2 / 2))
    noise = 1 + 0.2 * rng.randn(128)
    flat = features.revolution_line(noise, np.ones(128))[1]
    line = features.revolution_line(noise + 0.4 * wave, np.ones(128))[1]
    assert line > 2 * flat
