# -*- coding: utf-8 -*-

"""Feature table of the simulated records."""
from multiprocessing import Pool

import numpy as np

from . import features, simulate


def _vector(x):
    return list(features.extract(x).values())


def _session_table(job):
    index, n_records, seed = job
    rows, y, severity = [], [], []
    for x, fault, s in simulate.generate_session(index, n_records, seed):
        rows.append(_vector(x))
        y.append(fault)
        severity.append(s)
    return np.array(rows), y, severity


def build(n_sessions, n_records=5, seed=0, jobs=1):
    """Simulate all sessions. The result does not depend on jobs."""
    work = [(k, n_records, seed) for k in range(n_sessions)]
    if jobs > 1:
        pool = Pool(jobs)
        parts = pool.map(_session_table, work, chunksize=1)
        pool.close()
        pool.join()
    else:
        parts = [_session_table(w) for w in work]
    return {'X': np.vstack([p[0] for p in parts]),
            'y': np.concatenate([p[1] for p in parts]),
            'severity': np.concatenate([p[2] for p in parts]),
            'groups': np.repeat(np.arange(n_sessions),
                                n_records * len(simulate.CLASS_NAMES))}
