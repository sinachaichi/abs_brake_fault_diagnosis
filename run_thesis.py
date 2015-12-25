# -*- coding: utf-8 -*-

"""Repeat the experiment of the thesis and write results/thesis/.

    python run_thesis.py

Every procedure of absfault/thesis/evaluate.py runs with several random
seeds. The summary gives the mean and the range, not the best seed.
"""
from __future__ import print_function

import argparse
import os
from multiprocessing import Pool

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.tree import export_graphviz

from absfault.thesis import data, evaluate, plots

PROCEDURES = ['thesis', 'holdout', 'boosted']
AXIS = {'NBC': 'Kernel width step', 'kNN': 'Number of neighbours',
        'MLP': 'Hidden neurons', 'RBF': 'Number of neurons'}


def run(job):
    procedure, path, seed, values = job
    X, y, Xt, yt = data.load(path)
    result = getattr(evaluate, 'run_' + procedure)(
        X, y, Xt, yt, np.random.RandomState(seed), values)
    scores = dict((n, evaluate.efficiency(b['final'], yt))
                  for n, b in result['base'].items())
    scores['final'] = evaluate.efficiency(result['final'], yt)
    return scores, result if seed == 0 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--values', type=int, default=100,
                        help='number of parameter values to try')
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    path = os.path.join('data', 'thesis_simulated.mat')
    pool = Pool(args.jobs)
    if not os.path.exists(path):
        data.make_simulated(path, pool.map)
    yt = data.load(path)[3]
    out = os.path.join('results', 'thesis', 'simulated')
    if not os.path.isdir(out):
        os.makedirs(out)

    jobs = [(p, path, s, args.values)
            for p in PROCEDURES for s in range(args.seeds)]
    results = pool.map(run, jobs, chunksize=1)
    pool.close()
    pool.join()

    lines = ['simulated data, %d test records, %d random seeds' %
             (len(yt), args.seeds), '',
             'Efficiency (%)            mean    min    max']
    for p in PROCEDURES:
        part = [r for j, r in zip(jobs, results) if j[0] == p]
        for name in evaluate.NAMES + ['final']:
            if name in part[0][0]:
                v = 100 * np.array([scores[name] for scores, _ in part])
                lines.append('%-10s %-12s %6.2f %6.2f %6.2f' %
                             (p, name, v.mean(), v.min(), v.max()))
        first = part[0][1]
        lines += ['', 'confusion matrix, seed 0',
                  str(confusion_matrix(yt, first['final'])), '']
        plots.plot_classes(first['final'], yt, 'Final classes, ' + p,
                           os.path.join(out, p + '_final.png'))
        if p != 'thesis':
            continue
        for name in evaluate.NAMES:
            plots.plot_classes(first['base'][name]['final'], yt,
                               'Classification with ' + name,
                               os.path.join(out, name + '_classes.png'))
            plots.plot_curve(first['base'][name]['curve'], AXIS[name],
                             'Efficiency of ' + name,
                             os.path.join(out, name + '_efficiency.png'))
        export_graphviz(first['tree'], os.path.join(out, 'decision_tree.dot'))
    lines.append('In the "thesis" procedure the final trees are trained on '
                 'test records,\nso its efficiency is not an estimate for '
                 'new data. The other two are.')
    text = '\n'.join(lines)
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
