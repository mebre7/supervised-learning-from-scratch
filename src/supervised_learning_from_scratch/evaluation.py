"""Metrics from scratch, plots and the experiment log."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"
LOG = RESULTS / "experiment_results.csv"

def confusion(y_true, y_pred):
    """[[TN, FP], [FN, TP]]"""
    m = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m

def roc_auc(y_true, score):
    pos, neg = score[y_true == 1], score[y_true == 0]
    diff = pos[:, None] - neg[None, :]                  # every positive against every negative
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())

def evaluate(y_true, y_pred, score=None):
    (tn, fp), (fn, tp) = confusion(y_true, y_pred)
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {"accuracy": float(accuracy), "precision": float(precision),
           "recall": float(recall), "f1": float(f1)}
    if score is not None:
        out["roc_auc"] = roc_auc(y_true, score)
    return out

def save_plot(name):
    """Save the current figure to results/plots and show it."""
    (RESULTS / "plots").mkdir(parents=True, exist_ok=True)
    plt.savefig(RESULTS / "plots" / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()

def log_results(experiment, table):
    """Write rows to the single results CSV, replacing this experiment's old rows."""
    new = table.copy()
    new.insert(0, "experiment", experiment)
    if LOG.exists():
        old = pd.read_csv(LOG)
        new = pd.concat([old[old.experiment != experiment], new], ignore_index=True)
    RESULTS.mkdir(exist_ok=True)
    new.to_csv(LOG, index=False)

def read_results(experiment):
    log = pd.read_csv(LOG)
    return log[log.experiment == experiment].dropna(axis=1, how="all")
