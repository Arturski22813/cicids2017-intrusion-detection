"""Metrics, validation-only threshold choice, latency and slow-down perturbation."""
import time
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_curve)

MAX_FPR = 0.01


def choose_threshold(y, p, max_fpr=MAX_FPR):
    """Validation sweep: highest attack-F1 among thresholds whose FPR stays within 1%."""
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=True)
    P, N = (y == 1).sum(), (y == 0).sum()
    tp, fp = tpr * P, fpr * N
    f1 = 2 * tp / np.maximum(tp + fp + P, 1)
    f1[(fpr > max_fpr) | ~np.isfinite(thr)] = -1
    return float(thr[np.argmax(f1)])


def metrics(y, p, thr):
    d = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, d, labels=[0, 1]).ravel()
    return {"pr_auc": average_precision_score(y, p), "precision": precision_score(y, d, zero_division=0),
            "recall": recall_score(y, d), "macro_f1": f1_score(y, d, average="macro"),
            "weighted_f1": f1_score(y, d, average="weighted"), "fpr": fp / (fp + tn),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def latency_ms_per_1000(predict, X, repeats=100):
    """Median wall-clock time to score one batch of 1,000 flows."""
    predict(X[:1000]); t = []
    for i in range(repeats):
        j = (i * 1000) % (len(X) - 1000)
        a = time.perf_counter(); predict(X[j:j + 1000]); t.append(time.perf_counter() - a)
    return float(np.median(t) * 1000)


def slow_down(df, k):
    """Same packets sent k times slower: durations and gaps x k, rates / k, counts and sizes unchanged."""
    out = df.copy()
    for c in out.columns:
        if "IAT" in c or c == "Flow Duration" or c.startswith(("Active", "Idle")):
            out[c] = out[c] * k
        elif c.endswith("/s"):
            out[c] = out[c] / k
    return out
