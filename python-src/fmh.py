# SPDX-License-Identifier: GPL-3.0-or-later
# Python adaptation of TPAMI_FMH.java (Miguel Garcia Torres, UPO).
"""FMH feature selection on discrete data, following TPAMI_FMH.java.

FMH retains the initial descending SU(Xj, Y) order. It applies the
configured relevance threshold, then performs pairwise redundancy
pruning after the first selection and combined multivariate/pairwise
redundancy pruning after subsequent selections.

The API follows fcbf.py: NumPy, pandas and Polars interfaces return an
FSSolution with zero-based positional indices. Data must already be
discretized; no discretization or supervised fitting is performed here.
"""

import math

import numpy as np
import pandas as pd

from fs_utils import FSAlgorithm, FSSolution

try:
    from rfmsu.stat_utils import symmetrical_uncertainty_nvalues
    from rfmsu.mstat_utils import multivariate_symmetrical_uncertainty_X
except ModuleNotFoundError as exc:
    if exc.name != "rfmsu":
        raise
    from stat_utils import symmetrical_uncertainty_nvalues
    from mstat_utils import multivariate_symmetrical_uncertainty_X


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

    This mirrors the code in mh.py, keeping both implementation files
    independently importable. Category renumbering preserves empirical
    information measures and avoids huge histograms for sparse codes.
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


def _select_features(X, y, threshold, log_threshold):
    """Return the FMH subset and the effective threshold used."""
    tdata, ndvalues, labels, nclasses = _prepare_discrete(X, y)
    nfeatures = len(tdata)
    if nfeatures == 0:
        return set(), threshold

    def su(i, j):
        return symmetrical_uncertainty_nvalues(
            tdata[i], int(ndvalues[i]), tdata[j], int(ndvalues[j])
        )

    relevance = np.array([
        symmetrical_uncertainty_nvalues(
            tdata[j], int(ndvalues[j]), labels, nclasses
        )
        for j in range(nfeatures)
    ], dtype=float)

    # Fixed SU ranking: unlike MH, never rerank with target MSU.
    candidates = sorted(
        range(nfeatures), key=relevance.__getitem__, reverse=True
    )

    if log_threshold and nfeatures >= 3:
        # Literal Java rule: msu[index], not msu[sortedFeatures[index]].
        # This is the original column index, not a rank/quantile.
        # For fewer than three features the Java expression is invalid;
        # use the configured threshold instead.
        index = nfeatures - int(nfeatures / math.log2(nfeatures)) - 1
        threshold = float(relevance[index])

    # Remove the low-relevance tail, but always retain the highest-ranked
    # feature (Java sets imax=0 when all SU values fall below the threshold).
    while len(candidates) > 1 and relevance[candidates[-1]] <= threshold:
        candidates.pop()

    # First iteration: Java applies ONLY pairwise SU redundancy.
    xi = candidates[0]
    selected = {xi}
    survivors = []
    for xj in candidates[1:]:
        if su(xi, xj) >= relevance[xj]:
            continue
        survivors.append(xj)
    candidates = survivors

    # Later iterations: fixed order and multivariate/pairwise redundancy.
    # Survivors have the same ordering as the Java removed[] scan.
    while candidates:
        xi = candidates.pop(0)
        selected.add(xi)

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

    return selected, threshold


class FMH(FSAlgorithm):
    """FMH feature selection (Java TPAMI_FMH).

    Parameters
    ----------
    X : numpy.ndarray of shape (n_samples, n_features)
        Discrete nonnegative integer predictors.
    y : numpy.ndarray of shape (n_samples,)
        Discrete nonnegative integer target.
    threshold : float, default 0.0
        Discard candidates whose initial SU with the target is <= threshold.
        Always keep the highest-ranked candidate, even if it fails.
    log_threshold : bool, default False
        Use the automatic threshold expression from the Java source
        (when there are at least three predictors). For one or two
        predictors, fall back to the configured threshold.

    Attributes
    ----------
    solution : FSSolution
        Selected zero-based indices; score remains NaN because the Java
        FMH implementation does not evaluate/set a solution score.
    threshold : float
        Configured threshold, replaced by the effective threshold after a
        search with log_threshold enabled (matching the Java behavior).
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
        """Execute FMH and replace the previous solution."""
        features, threshold = _select_features(
            self.X, self.y, self.threshold, self.apply_nlogn_threshold
        )
        self.threshold = threshold
        self.solution.setFeatures(features)
        self.solution.setScore(np.nan)
        return self.solution


class FMH_df(FMH):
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


class FMH_pl(FMH):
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
TPAMI_FMH = FMH
__all__ = ["FMH", "FMH_df", "FMH_pl", "TPAMI_FMH"]
