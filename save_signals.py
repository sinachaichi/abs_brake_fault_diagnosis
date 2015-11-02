# -*- coding: utf-8 -*-

"""Write the simulated raw signals to data/signals as .mat files.

    python save_signals.py

Every file holds 10 sessions. The signals are stored as the 16 bit converter
values: acceleration in g = signals * scale. Only a sample at the +10 g limit
is one step lower than in the simulator.
"""
from __future__ import print_function

import os
from multiprocessing import Pool

import numpy as np
from scipy.io import savemat

from absfault import simulate

SETS = [('train', 0, 160), ('test1', 1, 60), ('test2', 2, 60)]
PER_FILE = 10
FOLDER = os.path.join('data', 'signals')
SCALE = 10.0 / 2 ** 15


def to_integer(signals):
    values = np.round(np.array(signals) / SCALE)
    return np.clip(values, -2 ** 15, 2 ** 15 - 1).astype(np.int16)


def write(job):
    name, seed, first = job
    signals, label, severity, session, healthy, healthy_session = (
        [], [], [], [], [], [])
    for k in range(first, first + PER_FILE):
        for x, fault, s in simulate.generate_session(k, 5, seed):
            signals.append(x)
            label.append(fault)
            severity.append(s)
            session.append(k)
        for x in simulate.generate_baseline(k, seed=seed):
            healthy.append(x)
            healthy_session.append(k)
    path = os.path.join(FOLDER, '%s_sessions_%03d_%03d.mat' %
                        (name, first, first + PER_FILE - 1))
    savemat(path, {
        'signals': to_integer(signals), 'label': np.array(label),
        'severity': np.array(severity), 'session': np.array(session),
        'reference_signals': to_integer(healthy),
        'reference_session': np.array(healthy_session),
        'scale': SCALE, 'sampling_rate': simulate.FS,
        'class_names': np.array(simulate.CLASS_NAMES, dtype=object),
        'note': 'SIMULATED DATA.',
    }, do_compression=True, oned_as='column')
    return path


def main():
    if not os.path.isdir(FOLDER):
        os.makedirs(FOLDER)
    jobs = [(name, seed, first) for name, seed, n in SETS
            for first in range(0, n, PER_FILE)]
    pool = Pool(4)
    for path in pool.imap(write, jobs):
        print(path)
    pool.close()
    pool.join()


if __name__ == '__main__':
    main()
