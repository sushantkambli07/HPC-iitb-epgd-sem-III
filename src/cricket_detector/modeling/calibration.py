"""Probability calibration from the model-selection CV folds (Phase B, item B1).

With ``probability=True`` libsvm calibrates every fit with its own internal 5-fold
cross-validation (5 extra fits per class pair), then:

* fits one Platt sigmoid per class pair on the out-of-fold one-vs-one decision values, and
* turns the pairwise probabilities of a sample into class probabilities by *pairwise coupling*
  (Wu, Lin and Weng 2004, method 2; ``multiclass_probability`` in libsvm's ``svm.cpp``).

The pipeline already runs a 5-fold CV of the same SVC to choose the model, so out-of-fold
decision values exist for free. ``training.models.svc.calibration: cv_folds`` uses them with the
same two steps:

1. every CV fold also returns the one-vs-one decision values of its held-out rows; together
   they cover every training row once;
2. per class pair, a Platt sigmoid is fitted on the rows of those two classes;
3. the final SVC is a plain fit (``probability=False``): one libsvm fit instead of six.

The method is libsvm's; only the folds differ (the model-selection folds instead of libsvm's
own random folds). The labels from ``predict`` are unchanged (the one-vs-one vote does not use
the calibration), but the probabilities move a little, so the confidence-margin rule can move
some tiles. That is why B1 is gated, not bit-identical.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin

#: libsvm clips pairwise probabilities to [MIN_PROB, 1 - MIN_PROB] before coupling.
MIN_PROB = 1e-7


def class_pairs(n_classes: int) -> list[tuple[int, int]]:
    """Class index pairs in the order of scikit-learn's one-vs-one decision values."""
    return list(combinations(range(n_classes), 2))


def fit_platt(decision: np.ndarray, positive: np.ndarray) -> tuple[float, float]:
    """Fit ``P(positive | f) = 1 / (1 + exp(A f + B))`` (Platt 1999).

    Uses the smoothed targets of Lin, Lin and Weng (2007), as libsvm and scikit-learn do:
    ``(N+ + 1) / (N+ + 2)`` for positives and ``1 / (N- + 2)`` for negatives.
    Returns ``(A, B)``.
    """
    f = np.asarray(decision, dtype=np.float64).ravel()
    pos = np.asarray(positive, dtype=bool).ravel()
    n_pos = int(pos.sum())
    n_neg = int(pos.size - n_pos)
    target = np.where(pos, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))

    def loss_and_grad(ab: np.ndarray) -> tuple[float, np.ndarray]:
        z = ab[0] * f + ab[1]
        # -[t log p + (1 - t) log(1 - p)] with p = 1 / (1 + e^z)  ==  log(1 + e^z) - (1 - t) z
        loss = np.logaddexp(0.0, z) - (1.0 - target) * z
        grad_z = target - expit(-z)  # d loss / dz = t - p
        return float(loss.sum()), np.array([float(grad_z @ f), float(grad_z.sum())])

    start = np.array([0.0, np.log((n_neg + 1.0) / (n_pos + 1.0))])
    result = minimize(loss_and_grad, start, jac=True, method="L-BFGS-B")
    return float(result.x[0]), float(result.x[1])


def fit_pairwise_platt(decision_ovo: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """One Platt sigmoid per class pair, on the rows of those two classes; shape ``(n_pairs, 2)``.

    A positive one-vs-one decision value is a vote for the first class of the pair, so the
    sigmoid gives P(first class | first or second), as libsvm's ``probA`` / ``probB`` do.
    """
    decision_ovo = np.asarray(decision_ovo, dtype=np.float64)
    y = np.asarray(y)
    pairs = class_pairs(len(classes))
    if decision_ovo.ndim != 2 or decision_ovo.shape[1] != len(pairs):
        raise ValueError(f"expected one-vs-one decision values of shape (n, {len(pairs)}), "
                         f"got {decision_ovo.shape}")
    params = []
    for k, (i, j) in enumerate(pairs):
        rows = (y == classes[i]) | (y == classes[j])
        params.append(fit_platt(decision_ovo[rows, k], y[rows] == classes[i]))
    return np.asarray(params)


def pairwise_coupling(r: np.ndarray) -> np.ndarray:
    """libsvm's ``multiclass_probability`` for many rows at once.

    ``r[:, i, j]`` is P(class i | class i or j). Solves Wu, Lin and Weng's (2004) method 2 by
    libsvm's fixed-point iteration, row by row (each row stops when it has converged).
    """
    n, k, _ = r.shape
    Q = np.empty((n, k, k))
    for t in range(k):
        Q[:, t, t] = sum(r[:, j, t] ** 2 for j in range(k) if j != t)
        for j in range(k):
            if j != t:
                Q[:, t, j] = -r[:, j, t] * r[:, t, j]
    p = np.full((n, k), 1.0 / k)
    eps = 0.005 / k
    active = np.ones(n, dtype=bool)
    for _ in range(max(100, k)):
        Qp = np.einsum("ntj,nj->nt", Q, p)
        pQp = np.einsum("nt,nt->n", p, Qp)
        active &= np.abs(Qp - pQp[:, None]).max(axis=1) >= eps
        if not active.any():
            break
        a = np.flatnonzero(active)
        pa, Qpa, pQpa, Qa = p[a], Qp[a], pQp[a], Q[a]
        for t in range(k):
            diff = (-Qpa[:, t] + pQpa) / Qa[:, t, t]
            pa[:, t] += diff
            pQpa = (pQpa + diff * (diff * Qa[:, t, t] + 2 * Qpa[:, t])) / (1 + diff) / (1 + diff)
            Qpa = (Qpa + diff[:, None] * Qa[:, t, :]) / (1 + diff)[:, None]
            pa /= (1 + diff)[:, None]
        p[a] = pa
    return p


def coupled_proba(decision_ovo: np.ndarray, params: np.ndarray, n_classes: int) -> np.ndarray:
    """Class probabilities from one-vs-one decision values, as libsvm's ``predict_probability``."""
    decision_ovo = np.asarray(decision_ovo, dtype=np.float64)
    r = np.zeros((len(decision_ovo), n_classes, n_classes))
    for k, (i, j) in enumerate(class_pairs(n_classes)):
        a, b = params[k]
        pij = np.clip(expit(-(a * decision_ovo[:, k] + b)), MIN_PROB, 1 - MIN_PROB)
        r[:, i, j] = pij
        r[:, j, i] = 1 - pij
    return pairwise_coupling(r)


class FoldCalibratedSVC(ClassifierMixin, BaseEstimator):
    """A plain-fit SVC plus pairwise Platt sigmoids fitted on the CV folds (B1).

    Built by the trainer from parts that already exist; ``fit`` is not supported. ``svc`` must
    have ``decision_function_shape="ovo"``. ``predict`` is the SVC's own one-vs-one vote
    (identical to the Sem-1 labels); ``predict_proba`` couples the fold-calibrated pairwise
    probabilities like libsvm.
    """

    def __init__(self, svc=None, calibrators=None):
        self.svc = svc
        self.calibrators = calibrators

    def fit(self, X, y):
        raise NotImplementedError("FoldCalibratedSVC is assembled by the trainer (calibration: cv_folds)")

    @property
    def classes_(self) -> np.ndarray:
        return self.svc.classes_

    @property
    def n_support_(self) -> np.ndarray:
        return self.svc.n_support_

    def decision_function(self, X) -> np.ndarray:
        """One-vs-one decision values, one column per class pair."""
        return self.svc.decision_function(X)

    def predict(self, X) -> np.ndarray:
        return self.svc.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return coupled_proba(self.svc.decision_function(X), np.asarray(self.calibrators),
                             len(self.svc.classes_))
