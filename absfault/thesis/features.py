# -*- coding: utf-8 -*-

"""Statistical and spectral features of one vibration record (table 4-2)."""
from collections import OrderedDict

import numpy as np

from ..simulate import FS

MOMENT_ORDERS = (3, 4, 5, 6)
N_WINDOWS = 4
EPS = np.finfo(float).eps


def dominant_frequencies(x, fs=float(FS), n_windows=N_WINDOWS):
    """Frequency with the largest amplitude in each window of the signal."""
    peaks = []
    for part in np.array_split(x, n_windows):
        spectrum = np.abs(np.fft.rfft(part - part.mean()))
        peaks.append(np.argmax(spectrum) * fs / len(part))
    return peaks


def extract(x, fs=float(FS)):
    """Return an OrderedDict of feature name -> value."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = x.mean()
    centred = x - mean
    std = x.std(ddof=1)
    var = std ** 2
    rms = np.sqrt(np.mean(x ** 2))
    magnitude = np.abs(x) + EPS
    peak = magnitude.max()

    f = OrderedDict()
    f['rms'] = rms
    f['kurtosis'] = np.sum(centred ** 4) / ((n - 1) * std ** 4)
    f['skewness'] = np.sum(centred ** 3) / ((n - 1) * std ** 3)
    f['std'] = std
    f['variance'] = var
    f['mean'] = mean
    f['median'] = np.median(x)
    f['minimum'] = x.min()
    f['maximum'] = x.max()
    # A zero mean signal has no useful geometric or harmonic mean, and its
    # impulse factor diverges, so these three use the absolute value.
    f['impulse_factor'] = peak / magnitude.mean()
    f['crest_factor'] = peak / rms
    f['geometric_mean'] = np.exp(np.mean(np.log(magnitude)))
    f['harmonic_mean'] = n / np.sum(1.0 / magnitude)
    for m in MOMENT_ORDERS:
        f['moment_%d' % m] = np.sum(centred ** m) / (n - 1)
    energy = np.sum(x ** 2)
    f['energy'] = energy
    p = x ** 2 / energy
    f['entropy'] = -np.sum(p * np.log(p + EPS))
    f['fm4'] = np.mean(centred ** 4) / np.mean(centred ** 2) ** 2
    for i, freq in enumerate(dominant_frequencies(x, fs)):
        f['dominant_frequency_%d' % (i + 1)] = freq
    return f
