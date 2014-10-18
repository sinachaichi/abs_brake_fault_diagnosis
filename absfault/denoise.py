# -*- coding: utf-8 -*-

"""Wavelet denoising: Coiflet, two levels, soft universal threshold."""
import numpy as np
import pywt

WAVELET = 'coif3'
LEVEL = 2


def denoise(signal, wavelet=WAVELET, level=LEVEL):
    """Return (denoised signal, estimated noise)."""
    signal = np.asarray(signal, dtype=float)
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    universal = np.sqrt(2 * np.log(len(signal)))
    cleaned = [coeffs[0]]
    for detail in coeffs[1:]:
        # Coloured noise: the noise level is estimated separately per level.
        sigma = np.median(np.abs(detail)) / 0.6745
        limit = sigma * universal
        cleaned.append(np.sign(detail) *
                       np.maximum(np.abs(detail) - limit, 0))
    result = pywt.waverec(cleaned, wavelet)[:len(signal)]
    return result, signal - result
