# -*- coding: utf-8 -*-

"""Naive Bayes classifier with a kernel density estimate per feature."""
import numpy as np


class KernelNaiveBayes(object):
    """Gaussian kernels. width scales the rule of thumb bandwidth."""

    def __init__(self, width=1.0):
        self.width = width

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.samples_, self.bandwidth_, self.log_prior_ = [], [], []
        for c in self.classes_:
            Xc = X[y == c]
            spread = np.median(np.abs(Xc - np.median(Xc, axis=0)),
                               axis=0) / 0.6745
            fallback = Xc.std(axis=0)
            spread = np.where(spread > 0, spread, fallback)
            spread = np.where(spread > 0, spread, 1e-6)
            self.samples_.append(Xc)
            self.bandwidth_.append(
                self.width * spread * (4.0 / (3 * len(Xc))) ** 0.2)
            self.log_prior_.append(np.log(len(Xc) / float(len(X))))
        return self

    def predict_proba(self, X, block=500):
        # In blocks, to limit the memory for the pairwise differences.
        return np.vstack([self._proba(X[i:i + block])
                          for i in range(0, len(X), block)])

    def _proba(self, X):
        scores = []
        for Xc, h, prior in zip(self.samples_, self.bandwidth_,
                                self.log_prior_):
            z = -0.5 * ((X[:, None, :] - Xc[None, :, :]) / h) ** 2
            top = z.max(axis=1)
            density = top + np.log(np.exp(z - top[:, None, :]).mean(axis=1))
            scores.append(prior + np.sum(density - np.log(h), axis=1))
        scores = np.array(scores).T
        p = np.exp(scores - scores.max(axis=1)[:, None])
        return p / p.sum(axis=1)[:, None]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
