# -*- coding: utf-8 -*-

"""Principal component analysis and linear discriminant projection."""
import numpy as np
from sklearn.lda import LDA


class PCA(object):
    """Keeps the components that explain the given share of the variance."""

    def __init__(self, share=0.95):
        self.share = share

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0, ddof=1)
        self.scale_ = np.where(scale > 0, scale, 1.0)
        _, s, vt = np.linalg.svd((X - self.mean_) / self.scale_,
                                 full_matrices=False)
        # Small data sets cannot support many components.
        s, vt = s[:max(1, len(X) // 5)], vt[:max(1, len(X) // 5)]
        ratio = np.cumsum(s ** 2) / np.sum(s ** 2)
        k = min(int(np.searchsorted(ratio, self.share)) + 1, len(s))
        # Whitening puts all components on one distance scale.
        self.components_ = (vt[:k].T * np.sqrt(len(X) - 1) / s[:k]).T
        return self

    def transform(self, X):
        return np.dot((X - self.mean_) / self.scale_, self.components_.T)


class Discriminant(object):
    """PCA for the numerical rank, then the directions that part the classes."""

    def fit(self, X, y):
        self.pca_ = PCA(share=0.999).fit(X)
        self.lda_ = LDA().fit(self.pca_.transform(X), y)
        return self

    def transform(self, X):
        return self.lda_.transform(self.pca_.transform(X))
