# SPDX-License-Identifier: GPL-3.0-or-later
# Python adaptation of TPAMI_MH.java (Miguel Garcia Torres, UPO).
"""MH feature selection on discrete data, following TPAMI_MH.java.

The search dynamically reranks surviving features by MSU(S + Xj + Y),
and removes Xj when max(MSU(S + Xj), SU(Xi, Xj)) >= SU(Xj, Y).
Here S includes the most recently selected feature Xi.

The API follows fcbf.py: NumPy, pandas and Polars interfaces return an
FSSolution with zero-based positional indices. Data must already be
discretized; no discretization or supervised fitting is performed here.
"""

import numpy as np
import pandas as pd

from fs_utils import FSAlgorithm, FSSolution

# Use the same statistics as RFMSU. Also permit the standalone utility
# layout used by fcbf.py if the rfmsu package itself is not installed.
try:
    from rfmsu.stat_utils import symmetrical_uncertainty_nvalues
    from rfmsu.mstat_utils import (
        multivariate_symmetrical_uncertainty_X,
        multivariate_symmetrical_uncertainty_Xy,
    )
except ModuleNotFoundError as exc:
    if exc.name != "rfmsu":
        raise
    from stat_utils import symmetrical_uncertainty_nvalues
    from mstat_utils import (
        multivariate_symmetrical_uncertainty_X,
        multivariate_symmetrical_uncertainty_Xy,
    )


def _check_arrays(X, y):
    """Validate a 2D discrete predictor matrix and a 1D discrete target."""
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError(
            "X must be 2D and y must be 1D with matching sample counts"
        )
    if X.shape[0] == 0:
        raise ValueError("At least one observation is required")
    for a in (X, y):
        if not np.issubdtype(a.dtype, np.integer) or np.any(a < 0):
            raise ValueError("X and y must contain nonnegative integer codes")
    return X, y


def _prepare_discrete(X, y):
    """Return feature-major, densely coded arrays and cardinalities.

    RFMSU's *_nvalues functions require codes in [0, cardinality).
    Renumbering categories independently preserves the empirical
    distribution and avoids allocating histograms for unobserved codes.
    Feature positions and sample order are unchanged.
    """
    X, y = _check_arrays(X, y)
    n_samples, n_features = X.shape
    tdata = np.empty((n_features, n_samples), dtype=np.int64)
    ndvalues = np.empty(n_features, dtype=np.int64)
    for j in range(n_features):
        values, inverse = np.unique(X[:, j], return_inverse=True)
        tdata[j] = inverse
        ndvalues[j] = len(values)
    classes, labels = np.unique(y, return_inverse=True)
    return tdata, ndvalues, labels.astype(np.int64, copy=False), len(classes)


def _select_features(X, y):
    """Return the MH subset and final selected relevance score."""
    tdata, ndvalues, labels, nclasses = _prepare_discrete(X, y)
    nfeatures = len(tdata)
    if nfeatures == 0:
        return set(), np.nan

    def su(i, j):
        return symmetrical_uncertainty_nvalues(
            tdata[i], int(ndvalues[i]), tdata[j], int(ndvalues[j])
        )

    # Java's arr_su_jc: pairwise feature-target relevance is fixed.
    relevance = np.array([
        symmetrical_uncertainty_nvalues(
            tdata[j], int(ndvalues[j]), labels, nclasses
        )
        for j in range(nfeatures)
    ], dtype=float)
    scores = relevance.copy()

    # Stable descending order. Ties initially follow column order;
    # after rescoring they retain the preceding candidate order.
    candidates = sorted(range(nfeatures), key=scores.__getitem__, reverse=True)
    selected = set()
    score = np.nan

    while candidates:
        xi = candidates.pop(0)
        selected.add(xi)
        score = float(scores[xi])

        # Recompute MSU(S, Xj, Y) for ALL remaining candidates.
        # Java FSSolution is a subset; use ascending positional indices.
        for xj in candidates:
            subset = sorted(selected | {xj})
            scores[xj] = multivariate_symmetrical_uncertainty_Xy(
                tdata, ndvalues, subset, labels, nclasses
            )
        candidates.sort(key=scores.__getitem__, reverse=True)

        # Remove redundancy without changing the original comparison.
        # Always calculate both terms, as in the Java source.
        survivors = []
        for xj in candidates:
            subset = sorted(selected | {xj})
            msu_sij = multivariate_symmetrical_uncertainty_X(
                tdata, ndvalues, subset
            )
            su_ij = su(xi, xj)
            mx_red = msu_sij if msu_sij > su_ij else su_ij
            if mx_red >= relevance[xj]:
                continue
            survivors.append(xj)
        candidates = survivors

    return selected, score


class MH(FSAlgorithm):
    """MH feature selection (Java TPAMI_MH).

    Parameters
    ----------
    X : numpy.ndarray of shape (n_samples, n_features)
        Discrete nonnegative integer predictors.
    y : numpy.ndarray of shape (n_samples,)
        Discrete nonnegative integer target.
    threshold : float, default 0.0
        Preserved for compatibility with the Java constructor. The
        original MH.search() does not apply this threshold.
    log_threshold : bool, default False
        Preserved for compatibility; MH.search() does not use this flag.

    Attributes
    ----------
    solution : FSSolution
        Selected zero-based indices and the relevance score of the last
        selected feature (initial SU, or MSU with the target thereafter).
    """

    def __init__(self, X, y, threshold=0.0, log_threshold=False):
        self.X, self.y = _check_arrays(X, y)
        self.threshold = float(threshold)
        self.apply_nlogn_threshold = bool(log_threshold)
        self.solution = FSSolution()

    def getThreshold(self):
        return self.threshold

    def setThreshold(self, threshold):
        self.threshold = float(threshold)

    def setLogThreshold(self, enabled=True):
        self.apply_nlogn_threshold = bool(enabled)

    def search(self) -> FSSolution:
        """Execute MH and replace the previous solution."""
        features, score = _select_features(self.X, self.y)
        self.solution.setFeatures(features)
        self.solution.setScore(score)
        return self.solution


class MH_df(MH):
    """Pandas interface; inputs are matched by row position, as in FCBF."""

    def __init__(self, X: pd.DataFrame, y: pd.Series | pd.DataFrame,
                 threshold=0.0, log_threshold=False):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        if isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError("y must have exactly one column")
            y = y.iloc[:, 0]
        if not isinstance(y, pd.Series):
            raise TypeError("y must be a pandas Series or one-column DataFrame")
        super().__init__(X.to_numpy(), y.to_numpy(), threshold, log_threshold)


class MH_pl(MH):
    """Polars interface; no Polars dependency unless instantiated."""

    def __init__(self, X, y, threshold=0.0, log_threshold=False):
        import polars as pl

        if not isinstance(X, pl.DataFrame):
            raise TypeError("X must be a polars.DataFrame")
        if isinstance(y, pl.DataFrame):
            if y.width != 1:
                raise ValueError("y must have exactly one column")
            y = y.to_series(0)
        if not isinstance(y, pl.Series):
            raise TypeError("y must be a polars.Series or one-column DataFrame")
        super().__init__(X.to_numpy(), y.to_numpy(), threshold, log_threshold)


# Alias matching the original Java class name.
TPAMI_MH = MH
__all__ = ["MH", "MH_df", "MH_pl", "TPAMI_MH"]
