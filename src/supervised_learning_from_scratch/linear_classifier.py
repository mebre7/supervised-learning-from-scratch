"""Single neuron with manual gradient descent, plus activation comparison."""
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))     # clip avoids overflow

def bce_loss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)                            # avoid log(0)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

class SingleNeuron:
    def __init__(self, lr=0.1, epochs=1000, init="zeros", seed=42):
        self.lr, self.epochs, self.init, self.seed = lr, epochs, init, seed

    def initialize(self, n_features):
        rng = np.random.default_rng(self.seed)
        scale = {"zeros": 0.0, "small_random": 0.01, "large_random": 5.0}[self.init]
        self.w = rng.normal(0, 1, n_features) * scale
        self.b = 0.0

    def forward(self, X):
        return sigmoid(X @ self.w + self.b)

    def gradients(self, X, y):
        error = self.forward(X) - y                         # dL/dz
        return X.T @ error / len(y), error.mean()

    def fit(self, X, y, X_val=None, y_val=None):
        self.initialize(X.shape[1])
        self.history = {"train": [], "val": []}
        for _ in range(self.epochs):
            grad_w, grad_b = self.gradients(X, y)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
            self.history["train"].append(bce_loss(y, self.forward(X)))
            if X_val is not None:                           # monitoring only, no updates
                self.history["val"].append(bce_loss(y_val, self.forward(X_val)))
        return self

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X, threshold=0.5):
        return (self.forward(X) >= threshold).astype(int)

ACTIVATIONS = {   # name: (f, derivative, negative target, threshold)
    "sign":       (lambda z: np.where(z >= 0, 1, -1), lambda z: np.zeros_like(z), -1, 0.0),
    "tanh":       (np.tanh, lambda z: 1 - np.tanh(z) ** 2, -1, 0.0),
    "softsign":   (lambda z: z / (1 + np.abs(z)), lambda z: 1 / (1 + np.abs(z)) ** 2, -1, 0.0),
    "linear":     (lambda z: z, lambda z: np.ones_like(z), 0, 0.5),
    "relu":       (lambda z: np.maximum(0, z), lambda z: (z > 0).astype(float), 0, 0.5),
    "leaky_relu": (lambda z: np.where(z > 0, z, 0.1 * z), lambda z: np.where(z > 0, 1.0, 0.1), 0, 0.5),
}

step_history = []

def train_activation(name, X_train, y_train, lr=0.1, epochs=1000, seed=42):
    """Return a function that maps X to (class predictions, ranking score)."""
    w = np.random.default_rng(seed).normal(0, 0.01, X_train.shape[1]); b = 0.0
    if name == "step":                                  # pocket perceptron
        best_w, best_b, best_acc = w.copy(), b, 0.0
        step_history.clear()
        for _ in range(epochs):
            error = (X_train @ w + b >= 0).astype(int) - y_train
            w -= lr * X_train.T @ error / len(y_train); b -= lr * error.mean()
            acc = ((X_train @ w + b >= 0).astype(int) == y_train).mean()
            step_history.append(acc)
            if acc > best_acc:                          # "pocket" the best TRAINING weights
                best_w, best_b, best_acc = w.copy(), b, acc
        w, b = best_w, best_b
        return lambda X: ((X @ w + b >= 0).astype(int), X @ w + b)
    f, df, low, threshold = ACTIVATIONS[name]
    target = np.where(y_train == 1, 1, low)
    for _ in range(epochs):
        z = X_train @ w + b
        dz = (f(z) - target) * df(z)
        w -= lr * X_train.T @ dz / len(y_train); b -= lr * dz.mean()
    return lambda X: ((f(X @ w + b) >= threshold).astype(int), X @ w + b)
