"""Common abstractions and results for feature-selection algorithms.

Feature subsets are represented by zero-based column indices. Scores are
optional and default to ``numpy.nan`` when an algorithm does not compute one.
"""

from abc import ABC, abstractmethod
import numpy as np


class FSSolution:
    """Store a selected feature subset and its optional evaluation score.

    Parameters
    ----------
    subset : iterable of int, optional
        Zero-based indices of the selected features. Copied into a set.
    score : float, default numpy.nan
        Quality score assigned by a feature-selection algorithm.
    """

    def __init__(self, subset=None, score=np.nan):
        """Initialize an independent set of features and a score."""
        self.subset = set() if subset is None else set(subset)
        self.score = score

    def reset(self):
        """Clear selected features and reset the score to NaN."""
        self.subset = set()
        self.score = np.nan

    def size(self):
        """Return the number of selected feature indices."""
        return len(self.subset)

    def setScore(self, score):
        """Assign an evaluation score (not validated or normalized)."""
        self.score = score

    def getScore(self):
        """Return the stored evaluation score, possibly NaN."""
        return self.score

    def addFeature(self, value):
        """Add one feature index; repeated indices have no effect."""
        self.subset.add(value)

    def removeFeature(self, feature):
        """Remove a selected index; raise KeyError when absent."""
        self.subset.remove(feature)

    def containsFeature(self, feature):
        """Return True when the specified feature index is selected."""
        return feature in self.subset

    def setFeatures(self, feats):
        """Replace the subset with a copy of an iterable of feature indices."""
        self.subset = set(feats)

    def getFeatures(self):
        """Return a new list of indices in ascending order."""
        return sorted(self.subset)

    def print(self):
        """Print ``(score, subset size)[sorted indices]`` to standard output."""
        print(f"({self.score},{len(self.subset)}){sorted(self.subset)}")


class FSAlgorithm(ABC):
    """Abstract base class for feature-selection search algorithms."""

    @abstractmethod
    def search(self) -> FSSolution:
        """Execute feature selection and return its :class:`FSSolution`."""
        raise NotImplementedError
