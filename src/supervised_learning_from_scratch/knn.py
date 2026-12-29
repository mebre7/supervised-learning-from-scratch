"""K-Nearest Neighbors from scratch (Euclidean & Manhattan only)."""
import numpy as np


def pairwise_distances(A, B, metric="euclidean"):
    A = np.atleast_2d(np.asarray(A, dtype=float))
    B = np.atleast_2d(np.asarray(B, dtype=float))
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Feature mismatch: A has {A.shape[1]} cols, B has {B.shape[1]}")

    diff = A[:, None, :] - B[None, :, :]  # (n_A, n_B, d)

    if metric == "euclidean":
        return np.sqrt(np.sum(diff ** 2, axis=2))
    if metric == "manhattan":
        return np.sum(np.abs(diff), axis=2)
    raise ValueError(f"Unknown metric: {metric!r}. Choose 'euclidean' or 'manhattan'.")


class KNNClassifier:
    def __init__(self, k=5, metric="euclidean"):
        self.k = k
        self.metric = metric

    def fit(self, X, y):  # "training" is just storing the data
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=int)
        if len(y) != X.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        if not 1 <= self.k <= len(y):
            raise ValueError("k must be between 1 and the number of training rows")
        self.X, self.y = X, y
        return self

    def neighbors(self, X):
        d = pairwise_distances(X, self.X, metric=self.metric)
        return np.argsort(d, axis=1, kind="stable")[:, : self.k]

    def predict_proba(self, X):  # fraction of neighbours that are positive
        return self.y[self.neighbors(X)].mean(axis=1)

    def predict(self, X):
        labels = self.y[self.neighbors(X)]
        share = labels.mean(axis=1)
        pred = (share > 0.5).astype(int)
        tie = share == 0.5
        pred[tie] = labels[tie, 0]  # column 0 = nearest neighbour
        return pred