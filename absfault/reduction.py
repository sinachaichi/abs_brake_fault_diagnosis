# -*- coding: utf-8 -*-

"""Normalisation, whitening, feature selection and kernel PCA.

The equation numbers refer to chapter 3 of the thesis.
"""
import numpy as np
from scipy.spatial.distance import cdist


class MinMaxScaler(object):
    """Linear map of every feature to [low, high] (eq. 3.1)."""

    def __init__(self, low=-1.0, high=1.0):
        self.low, self.high = low, high

    def fit(self, X):
        self.min_ = X.min(axis=0)
        span = X.max(axis=0) - self.min_
        self.span_ = np.where(span > 0, span, 1.0)
        return self

    def transform(self, X):
        return (self.low + (self.high - self.low) *
                (X - self.min_) / self.span_)


class Standardizer(object):
    """Zero mean and unit variance (eq. 3.2)."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0, ddof=1)
        self.scale_ = np.where(scale > 0, scale, 1.0)
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_


class Whitener(object):
    """Unit covariance through V L^-1/2 V^T (eq. 3.3 and 3.4)."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        values, V = np.linalg.eigh(np.cov(X.T))
        values = np.maximum(values, 1e-12 * values.max())
        self.matrix_ = np.dot(V / np.sqrt(values), V.T)
        return self

    def transform(self, X):
        return np.dot(X - self.mean_, self.matrix_)


def scatter_matrices(X, y):
    """Within class, between class and mixture scatter (eq. 3.8 to 3.13)."""
    m0 = X.mean(axis=0)
    within = np.zeros((X.shape[1], X.shape[1]))
    between = np.zeros_like(within)
    for c in np.unique(y):
        Xc = X[y == c]
        p = len(Xc) / float(len(X))
        d = Xc - Xc.mean(axis=0)
        within += p * np.dot(d.T, d) / len(Xc)
        m = Xc.mean(axis=0) - m0
        between += p * np.outer(m, m)
    return within, between, within + between


def separability(X, y, kind='J3'):
    """Class separability J1, J2 or J3 (eq. 3.14 to 3.16)."""
    within, _, mixture = scatter_matrices(X, y)
    if kind == 'J1':
        return np.trace(mixture) / np.trace(within)
    ratio = np.dot(np.linalg.pinv(within), mixture)
    return np.linalg.det(ratio) if kind == 'J2' else np.trace(ratio)


def _subset_score(within, mixture, columns):
    rows = np.ix_(columns, columns)
    return np.trace(np.dot(np.linalg.pinv(within[rows]), mixture[rows]))


def select_forward(X, y, n_features):
    """Suboptimal search: add the feature that raises J3 most."""
    within, _, mixture = scatter_matrices(X, y)
    chosen = []
    while len(chosen) < n_features:
        rest = [j for j in range(X.shape[1]) if j not in chosen]
        chosen.append(max(rest, key=lambda j: _subset_score(
            within, mixture, chosen + [j])))
    return sorted(chosen)


def select_branch_and_bound(X, y, n_features):
    """Best subset for J3. Removing a feature never raises J3, so a branch
    that is already worse than the best subset can be skipped."""
    within, _, mixture = scatter_matrices(X, y)
    first = select_forward(X, y, n_features)
    best = [_subset_score(within, mixture, first), first]

    def search(columns, start):
        score = _subset_score(within, mixture, columns)
        if score <= best[0]:
            return
        if len(columns) == n_features:
            best[:] = [score, columns]
            return
        spare = len(columns) - n_features
        # Later removals only use higher positions, so no subset is repeated.
        for i in range(start, len(columns) - spare + 1):
            search(columns[:i] + columns[i + 1:], i)
    search(list(range(X.shape[1])), 0)
    return sorted(best[1])


def select_by_correlation(X, y, n_features):
    """High correlation with the classes, low correlation with each other."""
    T = (y[:, None] == np.unique(y)[None, :]).astype(float)
    Z = Standardizer().fit(X).transform(X)
    relevance = np.abs(np.dot(Z.T, Standardizer().fit(T).transform(T)) /
                       (len(X) - 1)).mean(axis=1)
    redundancy = np.abs(np.dot(Z.T, Z) / (len(X) - 1))
    chosen = [int(np.argmax(relevance))]
    while len(chosen) < n_features:
        score = relevance - redundancy[:, chosen].mean(axis=1)
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
    return sorted(chosen)


class KernelPCA(object):
    """PCA in the space of a kernel (eq. 3.39 to 3.48)."""

    def __init__(self, n_components=10, kernel='rbf', gamma=None, degree=3):
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree

    def _kernel(self, A, B):
        gamma = self.gamma or 1.0 / A.shape[1]
        if self.kernel == 'rbf':
            return np.exp(-gamma * cdist(A, B, 'sqeuclidean'))
        if self.kernel == 'polynomial':
            return (gamma * np.dot(A, B.T) + 1) ** self.degree
        if self.kernel == 'sigmoid':
            return np.tanh(gamma * np.dot(A, B.T))
        return np.dot(A, B.T)

    def fit(self, X):
        self.X_ = X
        K = self._kernel(X, X)
        self.column_mean_, self.mean_ = K.mean(axis=0), K.mean()
        K = K - self.column_mean_ - self.column_mean_[:, None] + self.mean_
        values, vectors = np.linalg.eigh(K)
        order = np.argsort(values)[::-1][:self.n_components]
        order = order[values[order] > 1e-10 * values.max()]
        self.values_ = values[order]
        self.alpha_ = vectors[:, order] / np.sqrt(self.values_)
        return self

    def transform(self, X):
        K = self._kernel(X, self.X_)
        K = (K - K.mean(axis=1)[:, None] - self.column_mean_ + self.mean_)
        return np.dot(K, self.alpha_)
