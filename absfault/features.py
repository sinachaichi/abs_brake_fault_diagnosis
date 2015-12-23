# -*- coding: utf-8 -*-

"""Time, spectral, wavelet, modal and demodulation features of a record."""
from collections import OrderedDict

import numpy as np
import pywt

from .denoise import denoise
from .simulate import FS

EPS = 1e-12
BANDS = [(20, 80), (80, 300), (300, 700), (700, 850), (850, 950),
         (950, 1100), (1100, 1700), (1700, 1850), (1850, 1950), (1950, 2100),
         (2100, 2400), (2400, 4500), (4500, 6000), (6000, 9000)]

# Frequency range of each structural mode, including its shift by a fault.
MODES = [('hydraulic', 60, 220), ('drum', 750, 1130), ('caliper', 1650, 2500),
         ('squeal', 4700, 5700), ('cavitation', 6500, 8500),
         ('floor', 9500, 11500)]
# Wider ranges in which the noise of drum and caliper dominates.
WIDE = [('drum', 560, 1330), ('caliper', 1450, 3200)]
BLOCK = 128
# The drum fault is found best with a wide band and short blocks.
DRUM_BAND = (300, 1250)
DRUM_BLOCK = 64


def block_energy(y, size=BLOCK):
    return (y[:len(y) - len(y) % size] ** 2).reshape(-1, size).mean(axis=1)


def revolution_line(energy, reference, fs=FS, size=BLOCK):
    """Strength of a level change locked to the slowing wheel.

    An out of round drum changes the noise level twice per revolution. The
    ABS pressure cycles change it as well, but they act on the caliper too,
    so dividing by the smoothed caliper level removes them. The rate falls
    during the stop: from 50 km/h it is about 5 to 9 Hz in the middle of a
    record and drops by 7 to 10 Hz per second. The energy is therefore
    correlated with falling chirps instead of fixed frequencies.

    Returns the strongest line, absolute and relative to all variation.
    """
    ones = np.ones(9)
    smooth = (np.convolve(reference, ones, 'same') /
              np.convolve(np.ones(len(reference)), ones, 'same'))
    e = energy / smooth
    t = np.arange(len(e)) * size / float(fs)
    t = t - t.mean()
    e = e / np.maximum(np.polyval(np.polyfit(t, e, 2), t), 0.1 * e.mean())
    e = e - e.mean()
    start, rate = np.meshgrid(np.arange(4.5, 10.1, 0.25), [-7.0, -8.5, -10.0])
    phase = np.outer(start.ravel(), t) + np.outer(rate.ravel(), t ** 2 / 2)
    line = np.max(np.abs(np.dot(np.exp(-2j * np.pi * phase), e)) ** 2) / len(e)
    return line, line / np.sum(e ** 2)


def _moving_mean(y, size):
    ones = np.ones(size)
    return np.convolve(y, ones, 'same') / np.convolve(np.ones(len(y)), ones,
                                                      'same')


def drum_line(drum, caliper, fs=FS, size=DRUM_BLOCK):
    """Evidence for a level change locked to the slowing wheel.

    Like revolution_line, but the mean level is fitted to a slow trend and to
    the log of the caliper level, and the evidence is averaged over all
    chirps instead of taking the strongest one. Finds milder faults.
    """
    n = len(drum)
    t = np.arange(n) * size / float(fs)
    t = t - t.mean()
    u = t / t.max()
    basis = np.array([np.ones(n), u, u ** 2,
                      np.log(_moving_mean(caliper, 7) + EPS)]).T
    weights = np.linalg.lstsq(basis, np.log(_moving_mean(drum, 7) + EPS))[0]
    level = np.exp(np.dot(basis, weights))
    ratio = drum / level
    q = np.linalg.qr(basis)[0]

    def remove_trend(rows):
        return rows - np.dot(np.dot(rows, q), q.T)
    r = remove_trend(ratio / ratio.mean() - 1)
    start, rate = np.meshgrid(np.arange(4.0, 11.1, 0.25), [-7.0, -8.5, -10.0])
    phase = 2 * np.pi * (np.outer(start.ravel(), t) +
                         np.outer(rate.ravel(), t ** 2 / 2))
    c, s = remove_trend(np.cos(phase)), remove_trend(np.sin(phase))
    cc, ss, cs = (c * c).sum(1), (s * s).sum(1), (c * s).sum(1)
    a, b = np.dot(c, r), np.dot(s, r)
    # Variance explained by each chirp, in units of the noise variance.
    gain = ((ss * a ** 2 - 2 * cs * a * b + cc * b ** 2) /
            (cc * ss - cs ** 2) / np.var(r))
    return np.log(np.mean(np.exp(np.minimum(gain / 2, 50))))


def modal(x, fs=FS):
    """Level, position and modulation of every structural mode."""
    n = len(x)
    f = OrderedDict()
    freq = np.fft.rfftfreq(n, 1.0 / fs)
    windowed = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    spectrum = np.fft.rfft(x)
    window = np.hanning(31) / np.hanning(31).sum()
    for name, low, high in MODES:
        inside = (freq >= low) & (freq < high)
        power, where = windowed[inside], freq[inside]
        centre = np.sum(where * power) / power.sum()
        f['level_' + name] = np.log(power.sum())
        f['centre_' + name] = centre
        f['width_' + name] = 0.5 * np.log(
            np.sum((where - centre) ** 2 * power) / power.sum())
        f['peak_' + name] = where[np.argmax(np.convolve(power, window,
                                                        'same'))]
        y = np.fft.irfft(np.where(inside, spectrum, 0), n)
        f['log_kurtosis_' + name] = np.log(np.mean(y ** 4) /
                                           np.mean(y ** 2) ** 2)
        level = np.log(block_energy(y) + EPS)
        f['level_std_' + name] = level.std()
        f['level_slope_' + name] = np.polyfit(
            np.linspace(-1, 1, len(level)), level, 1)[0]

    # Whitening removes the resonance and uses the noise of a wider range,
    # so the level is known more precisely at every moment.
    window = np.hanning(161) / np.hanning(161).sum()
    smooth = np.convolve(np.abs(spectrum) ** 2, window, 'same') + EPS
    energy = {}
    for name, low, high in WIDE:
        inside = (freq >= low) & (freq < high)
        y = np.fft.irfft(np.where(inside, spectrum / np.sqrt(smooth), 0), n)
        f['white_level_' + name] = np.mean(np.log(smooth[inside]))
        f['white_kurtosis_' + name] = np.log(np.mean(y ** 4) /
                                             np.mean(y ** 2) ** 2)
        energy[name] = block_energy(y) / np.mean(y ** 2)
    line, share = revolution_line(energy['drum'], energy['caliper'])
    f['revolution_line'] = np.log(line)
    f['revolution_share'] = np.log(share)
    levels = []
    for low, high in (DRUM_BAND, WIDE[1][1:]):
        inside = (freq >= low) & (freq < high)
        y = np.fft.irfft(np.where(inside, spectrum / np.sqrt(smooth), 0), n)
        levels.append(block_energy(y, DRUM_BLOCK) / np.mean(y ** 2))
    f['drum_line'] = drum_line(levels[0], levels[1], fs)
    return f


def extract(x, fs=FS):
    """Return an OrderedDict of feature name -> value.

    The mean is removed first. The sensor offset belongs to the measuring
    chain and would let a classifier recognise the session, not the fault.
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    f = modal(x, fs)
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
