# -*- coding: utf-8 -*-

"""Single layer perceptron and the network for nonlinear PCA (chapter 3)."""
import numpy as np

from .mlp import MLP
from .targets import one_hot


class Perceptron(object):
    """One threshold neuron per class, trained by error correction."""

    def __init__(self, rate=0.1, max_epochs=200, seed=0):
        self.rate = rate
        self.max_epochs = max_epochs
        self.seed = seed

    def _input(self, X):
        return np.hstack([X, np.ones((len(X), 1))])

    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)
        Z, T = self._input(X), one_hot(y, y.max() + 1)
        self.w_ = np.zeros((Z.shape[1], T.shape[1]))
        for _ in range(self.max_epochs):
            wrong = 0
            for i in rng.permutation(len(Z)):
                error = T[i] - (np.dot(Z[i], self.w_) > 0)
                if error.any():
                    self.w_ += self.rate * np.outer(Z[i], error)
                    wrong += 1
            if wrong == 0:
                break
        return self

    def predict(self, X):
        return np.argmax(np.dot(self._input(X), self.w_), axis=1)


class BottleneckMLP(MLP):
    """Three hidden layers (figure 3-2).

    The first two layers turn the inputs into n_features new features, the
    others classify them. All layers are trained together.
    """

    def __init__(self, n_features=3, n_hidden=20, max_epochs=1000,
                 max_fail=20, seed=None):
        MLP.__init__(self, n_hidden, max_epochs, max_fail, seed)
        self.n_features = n_features

    def _unpack(self, w):
        parts, start = [], 0
        for rows, columns in self.shape_:
            parts.append(w[start:start + rows * columns].reshape(rows,
                                                                 columns))
            start += rows * columns
        return parts

    def _layers(self, w, Z):
        """Inputs of every layer, each with a bias column, and the output."""
        inputs, signal = [Z], None
        for W in self._unpack(w):
            signal = np.tanh(np.dot(inputs[-1], W))
            inputs.append(np.hstack([signal, np.ones((len(Z), 1))]))
        return inputs[:-1], signal

    def _forward(self, w, Z):
        return self._layers(w, Z)

    def _gradient(self, w, Z, T):
        weights = self._unpack(w)
        inputs, O = self._layers(w, Z)
        delta = 2 * (O - T) * (1 - O ** 2) / T.size
        result = []
        for k in range(len(weights) - 1, -1, -1):
            result.insert(0, np.dot(inputs[k].T, delta).ravel())
            if k:
                delta = (np.dot(delta, weights[k][:-1].T) *
                         (1 - inputs[k][:, :-1] ** 2))
        return np.concatenate(result)

    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)
        self.low_ = X.min(axis=0)
        span = X.max(axis=0) - self.low_
        self.range_ = np.where(span > 0, span, 1.0)
        Z, T = self._scale(X), 2 * one_hot(y, y.max() + 1) - 1
        order, cut = rng.permutation(len(X)), int(round(0.8 * len(X)))
        train, val = order[:cut], order[cut:]
        sizes = [X.shape[1], self.n_hidden, self.n_features, self.n_hidden,
                 T.shape[1]]
        self.shape_ = [(a + 1, b) for a, b in zip(sizes[:-1], sizes[1:])]
        w = np.concatenate([
            (rng.randn(a, b) / np.sqrt(a)).ravel() for a, b in self.shape_])
        self.w_ = self._train(w, Z[train], T[train], Z[val], T[val])
        return self

    def transform(self, X):
        """The new features, which are the outputs of the second layer."""
        return self._layers(self.w_, self._scale(X))[0][2][:, :-1]
