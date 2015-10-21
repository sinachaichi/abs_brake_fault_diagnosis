# -*- coding: utf-8 -*-

"""Simulate the data, train the ensemble, test it and write results/.

Training data and test data come from different seeds, so they share neither
sessions nor signals. All choices are made by cross validation on the
training sessions. The test sets are only used for the final numbers.
"""
from __future__ import print_function

import argparse
import os

import numpy as np
from sklearn.metrics import confusion_matrix

from absfault import dataset, plots, simulate
from absfault.ensemble import NAMES, EnsembleClassifier

TRAIN_SEED = 0
TEST_SEEDS = [1, 2]
N_RECORDS = 5


def accuracy(p, y):
    return 100 * np.mean(np.argmax(p, axis=1) == y)


def accuracy_of_sessions(p, y):
    """One diagnosis from the mean probability of the stops of a session."""
    mean = p.reshape(-1, N_RECORDS, p.shape[1]).mean(axis=1)
    return accuracy(mean, y[::N_RECORDS])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-sessions', type=int, default=160)
    parser.add_argument('--test-sessions', type=int, default=60)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--out', default='results')
    args = parser.parse_args()
    if not os.path.isdir(args.out):
        os.makedirs(args.out)

    def load(sessions, seed):
        return dataset.load('data', sessions, N_RECORDS, seed, args.jobs)

    train = load(args.train_sessions, TRAIN_SEED)
    tests = [load(args.test_sessions, seed) for seed in TEST_SEEDS]
    X, y, groups = train['X'], train['y'], train['groups']
    model = EnsembleClassifier(jobs=args.jobs).fit(X, y, groups)
    # The first half of the columns does not use the healthy baseline.
    half = X.shape[1] // 2
    plain = EnsembleClassifier(jobs=args.jobs).fit(X[:, :half], y, groups)

    lines = ['Simulated data. Training: %d sessions, %d stops.' %
             (args.train_sessions, len(y)),
             'Each test set: %d other sessions, %d stops.' %
             (args.test_sessions, len(tests[0]['y'])), '',
             'Accuracy (%)' + ' ' * 18 +
             ''.join('  seed %d' % s for s in TEST_SEEDS)]
    names = NAMES + ['Ensemble']
    scores = dict((n, []) for n in names)
    several, without, outputs = [], [], []
    for test in tests:
        base = model.predict_base(test['X'])
        base['Ensemble'] = model.predict_proba(test['X'], base)
        for n in names:
            scores[n].append(accuracy(base[n], test['y']))
        several.append(accuracy_of_sessions(base['Ensemble'], test['y']))
        without.append(accuracy(plain.predict_proba(test['X'][:, :half]),
                                test['y']))
        outputs.append(np.argmax(base['Ensemble'], axis=1))

    def row(name, values):
        lines.append('%-30s' % name + ''.join('%8.2f' % v for v in values))
    for n in names:
        row(n, scores[n])
    row('Ensemble, 5 stops together', several)
    row('Ensemble, no healthy baseline', without)

    truth = np.concatenate([t['y'] for t in tests])
    severity = np.concatenate([t['severity'] for t in tests])
    final = np.concatenate(outputs)
    matrix = confusion_matrix(truth, final)
    lines += ['', 'Recall per class (ensemble, both test sets)']
    for i, name in enumerate(simulate.CLASS_NAMES):
        lines.append('%-20s %6.2f %%' % (name, 100.0 * matrix[i, i] /
                                         matrix[i].sum()))
    edges = [0.2, 0.4, 0.6, 0.8, 1.0]
    by_severity = []
    lines += ['', 'Accuracy by fault severity (ensemble, both test sets)']
    for low, high in zip(edges[:-1], edges[1:]):
        rows = (severity >= low) & (severity < high)
        by_severity.append(100 * np.mean(final[rows] == truth[rows]))
        lines.append('%.1f to %.1f  %6.2f %%  (%d stops)' %
                     (low, high, by_severity[-1], rows.sum()))
    lines += ['', 'Chosen parameters: ' +
              ', '.join('%s %s' % (n, model.chosen_[n]) for n in NAMES)]

    text = '\n'.join(lines)
    with open(os.path.join(args.out, 'summary.txt'), 'w') as f:
        f.write(text + '\n')
    print(text)

    def path(name):
        return os.path.join(args.out, name)
    plots.accuracy_bars(names, [np.mean(scores[n]) for n in names],
                        path('accuracy.png'))
    plots.confusion(matrix, path('confusion.png'))
    plots.severity_curve(edges, by_severity, path('severity.png'))
    rng = np.random.RandomState(1)
    session = simulate.make_session(rng)
    session['severity'][:] = 0.8
    plots.example_signals([simulate.record(session, c, rng)[0]
                           for c in range(len(simulate.CLASS_NAMES))],
                          path('signals.png'))


if __name__ == '__main__':
    main()
