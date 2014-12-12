# -*- coding: utf-8 -*-

"""One hidden layer perceptron trained with scaled conjugate gradients.

Both layers use tanh, inputs and targets are mapped to [-1, 1], the error is
the mean squared error, and training stops early on a validation part.
"""
import numpy as np

from .targets import one_hot, to_probability


class MLP(object):

    def __init__(self, n_hidden=20, max_epochs=1000, max_fail=6, seed=None):
        self.n_hidden = n_hidden
        self.max_epochs = max_epochs
        self.max_fail = max_fail
        self.seed = seed

    def _scale(self, X):
        Z = 2 * (X - self.low_) / self.range_ - 1
        return np.hstack([Z, np.ones((len(Z), 1))])

    def _unpack(self, w):
        cut = self.shape_[0][0] * self.shape_[0][1]
        return w[:cut].reshape(self.shape_[0]), w[cut:].reshape(self.shape_[1])

    def _forward(self, w, Z):
        W1, W2 = self._unpack(w)
        H = np.hstack([np.tanh(np.dot(Z, W1)), np.ones((len(Z), 1))])
        return H, np.tanh(np.dot(H, W2))

    def _error(self, w, Z, T):
        return np.mean((self._forward(w, Z)[1] - T) ** 2)

    def _gradient(self, w, Z, T):
        W2 = self._unpack(w)[1]
        H, O = self._forward(w, Z)
        d2 = 2 * (O - T) * (1 - O ** 2) / T.size
        d1 = np.dot(d2, W2[:-1].T) * (1 - H[:, :-1] ** 2)
        return np.concatenate([np.dot(Z.T, d1).ravel(),
                               np.dot(H.T, d2).ravel()])

    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)
        self.low_ = X.min(axis=0)
        span = X.max(axis=0) - self.low_
        self.range_ = np.where(span > 0, span, 1.0)
        Z, T = self._scale(X), 2 * one_hot(y, y.max() + 1) - 1

        # 70 / 15 / 15 division; the last part is left out of training.
        order = rng.permutation(len(X))
        a, b = int(round(0.70 * len(X))), int(round(0.85 * len(X)))
        train, val = order[:a], order[a:b]
        self.shape_ = [(Z.shape[1], self.n_hidden),
                       (self.n_hidden + 1, T.shape[1])]
        W1 = rng.uniform(-1, 1, self.shape_[0])
        W1 *= (0.7 * self.n_hidden ** (1.0 / X.shape[1]) /
               np.sqrt(np.sum(W1 ** 2, axis=0)))
        W2 = rng.uniform(-0.5, 0.5, self.shape_[1])
        w = np.concatenate([W1.ravel(), W2.ravel()])
        self.w_ = self._train(w, Z[train], T[train], Z[val], T[val])
        return self

    def _train(self, w, Z, T, Zv, Tv):
        """Scaled conjugate gradient, Moller (1993)."""
        lam, lam_bar, success = 5e-7, 0.0, True
        error = self._error(w, Z, T)
        r = -self._gradient(w, Z, T)
        p = r.copy()
        best_w, best_val, fails = w.copy(), self._error(w, Zv, Tv), 0
        for epoch in range(1, self.max_epochs + 1):
            p2 = np.dot(p, p)
            if p2 < 1e-20 or np.sqrt(np.dot(r, r)) < 1e-6:
                break
            if success:
                sigma = 5e-5 / np.sqrt(p2)
                s = (self._gradient(w + sigma * p, Z, T) + r) / sigma
                delta = np.dot(p, s)
            delta += (lam - lam_bar) * p2
            if delta <= 0:
                lam_bar = 2 * (lam - delta / p2)
                delta = -delta + lam * p2
                lam = lam_bar
            mu = np.dot(p, r)
            alpha = mu / delta
            new_w = w + alpha * p
            new_error = self._error(new_w, Z, T)
            ratio = 2 * delta * (error - new_error) / mu ** 2
            success = ratio >= 0
            if success:
                w, error = new_w, new_error
                r_new = -self._gradient(w, Z, T)
                lam_bar = 0.0
                if epoch % len(w) == 0:
                    p = r_new.copy()
                else:
                    beta = (np.dot(r_new, r_new) - np.dot(r_new, r)) / mu
                    p = r_new + beta * p
                r = r_new
                if ratio >= 0.75:
                    lam *= 0.25
                val_error = self._error(w, Zv, Tv)
                if val_error < best_val:
                    best_w, best_val, fails = w.copy(), val_error, 0
                else:
                    fails += 1
                    if fails >= self.max_fail:
                        break
            else:
                lam_bar = lam
            if ratio < 0.25:
                lam += delta * (1 - ratio) / p2
            if lam > 1e20:
                break
        return best_w

    def predict_proba(self, X):
        output = self._forward(self.w_, self._scale(X))[1]
        return to_probability((output + 1) / 2)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
