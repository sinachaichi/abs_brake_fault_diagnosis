# -*- coding: utf-8 -*-

"""Radial basis function network grown one neuron at a time.

At each step the candidate that lowers the squared error most becomes a
new centre (orthogonal least squares). Candidates are random training samples. The output layer is linear.
"""
import numpy as np
from scipy.spatial.distance import cdist

from .targets import one_hot, to_probability


class RBFNetwork(object):

    def __init__(self, n_neurons=50, spread=1.0,
                 max_candidates=600, seed=0):
        self.n_neurons = n_neurons
        self.spread = spread
        self.max_candidates = max_candidates
        self.seed = seed

    def _activation(self, X, centres):
        # The response is 0.5 at a distance equal to the spread.
        bias = np.sqrt(np.log(2)) / self.spread
        return np.exp(-(cdist(X, centres) * bias) ** 2)

    def fit(self, X, y):
        T = one_hot(y, y.max() + 1)
        rng = np.random.RandomState(self.seed)
        pool = X[rng.permutation(len(X))[:self.max_candidates]]
        P = self._activation(X, pool)
        W = P - P.mean(axis=0)
        residual = T - T.mean(axis=0)
        chosen = []
        start = np.sum(W ** 2, axis=0)
        for _ in range(min(self.n_neurons, len(pool))):
            norms = np.sum(W ** 2, axis=0)
            usable = norms > 1e-10 * np.maximum(start, 1e-300)
            usable[chosen] = False
            if not usable.any():
                break
            gain = np.zeros(len(norms))
            gain[usable] = (np.sum(np.dot(W.T, residual) ** 2, axis=1)[usable]
                            / norms[usable])
            best = int(np.argmax(gain))
            if gain[best] <= 0:
                break
            chosen.append(best)
            q = W[:, best] / np.sqrt(norms[best])
            residual = residual - np.outer(q, np.dot(q, residual))
            W = W - np.outer(q, np.dot(q, W))
        self.centres_ = pool[chosen]
        A = np.hstack([P[:, chosen], np.ones((len(X), 1))])
        self.weights_ = np.linalg.lstsq(A, T)[0]
        return self

    def predict_proba(self, X):
        A = np.hstack([self._activation(X, self.centres_),
                       np.ones((len(X), 1))])
        return to_probability(np.dot(A, self.weights_))

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
