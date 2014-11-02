# -*- coding: utf-8 -*-

"""Time, spectral, wavelet and envelope features of a record."""
from collections import OrderedDict

import numpy as np
import pywt

from .denoise import denoise
from .simulate import FS

EPS = 1e-12
BANDS = [(20, 80), (80, 300), (300, 700), (700, 850), (850, 950),
         (950, 1100), (1100, 1700), (1700, 1850), (1850, 1950), (1950, 2100),
         (2100, 2400), (2400, 4500), (4500, 6000), (6000, 9000)]


def extract(x, fs=FS):
    """Return an OrderedDict of feature name -> value.

    The mean is removed first. The sensor offset belongs to the measuring
    chain and would let a classifier recognise the session, not the fault.
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    f = OrderedDict()
    x = denoise(x)[0]
    n = len(x)

    rms = np.sqrt(np.mean(x ** 2)) + EPS
    magnitude = np.abs(x)
    f['log_rms'] = np.log(rms)
    f['skewness'] = np.mean(x ** 3) / rms ** 3
    f['log_kurtosis'] = np.log(np.mean(x ** 4) / rms ** 4)
    f['log_crest_factor'] = np.log(magnitude.max() / rms)
    f['log_impulse_factor'] = np.log(magnitude.max() / magnitude.mean())
    p = x ** 2 / np.sum(x ** 2)
    f['entropy'] = -np.sum(p * np.log(p + EPS))

    power = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    freq = np.fft.rfftfreq(n, 1.0 / fs)
    total = power.sum()
    f['spectral_centroid'] = np.sum(freq * power) / total
    for low, high in BANDS:
        inside = (freq >= low) & (freq < high)
        f['log_band_%d_%d' % (low, high)] = np.log(
            power[inside].sum() / total + EPS)
    for name, low, high in (('drum', 700, 1200), ('caliper', 1600, 2500)):
        inside = (freq >= low) & (freq < high)
        f['centroid_' + name] = (np.sum(freq[inside] * power[inside]) /
                                 power[inside].sum())

    coeffs = pywt.wavedec(x, 'coif3', level=5)
    energy = np.array([np.sum(c ** 2) for c in coeffs])
    for i, value in enumerate(np.log(energy / energy.sum() + EPS)):
        f['log_wavelet_%d' % i] = value

    # Slow changes of the level in the drum band and in the whole signal.
    spectrum = np.fft.rfft(x)
    drum = np.fft.irfft(np.where((freq >= 700) & (freq < 1200),
                                 spectrum, 0), n)
    for name, y in (('all', x), ('drum', drum)):
        blocks = (y[:n - n % 256] ** 2).reshape(-1, 256).mean(axis=1)
        envelope = np.sqrt(blocks)
        envelope = envelope / envelope.mean()
        f['envelope_std_' + name] = envelope.std()
        slope = np.polyfit(np.linspace(-1, 1, len(envelope)), envelope, 1)[0]
        f['envelope_slope_' + name] = slope
        change = np.abs(np.fft.rfft(envelope - envelope.mean())) ** 2
        rate = np.fft.rfftfreq(len(envelope), 256.0 / fs)
        inside = (rate >= 5) & (rate <= 20)
        f['log_envelope_5_20_' + name] = np.log(
            change[inside].sum() / (change.sum() + EPS) + EPS)
    return f
