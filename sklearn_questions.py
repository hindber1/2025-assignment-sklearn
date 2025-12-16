import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.base import ClassifierMixin

from sklearn.model_selection import BaseCrossValidator

from sklearn.utils.validation import check_is_fitted
from sklearn.utils.validation import validate_data
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.utils.multiclass import type_of_target


class KNearestNeighbors(ClassifierMixin, BaseEstimator):
    """KNearestNeighbors classifier."""

    def __init__(self, n_neighbors=1):  # noqa: D107
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        X, y = validate_data(self, X, y, reset=True)

        y_type = type_of_target(y)
        if y_type == "continuous":
            raise ValueError(f"Unknown label type: {y_type!r}")

        if self.n_neighbors <= 0:
            raise ValueError("n_neighbors must be positive.")
        n_samples = X.shape[0]
        if self.n_neighbors > n_samples:
            raise ValueError(
                f"n_samples = {n_samples} should be >= n_neighbors"
                )

        self.X_ = X
        self.y_ = y
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)

        distances = pairwise_distances(X, self.X_)
        idx = np.argsort(distances, axis=1)[:, : self.n_neighbors]
        neighbor_labels = self.y_[idx]

        y_pred = []
        for labels in neighbor_labels:
            values, counts = np.unique(labels, return_counts=True)
            y_pred.append(values[np.argmax(counts)])

        return np.asarray(y_pred)

    def score(self, X, y):
        X, y = validate_data(self, X, y, reset=False)
        y_pred = self.predict(X)
        return float(np.mean(y_pred == y))


class MonthlySplit(BaseCrossValidator):
    def __init__(self, time_col='index'):
        self.time_col = time_col

    def get_n_splits(self, X, y=None, groups=None):
        """Return the number of splitting iterations in the cross-validator."""
        times = self._get_times(X)
        months = times.to_period("M")
        return max(len(np.unique(months)) - 1, 0)

    def split(self, X, y=None, groups=None):
        """Generate indices to split data into training and test set."""
        times = self._get_times(X)
        months = times.to_period("M")
        unique_months = np.sort(np.unique(months))

        for i in range(len(unique_months) - 1):
            idx_train = np.where(months == unique_months[i])[0]
            idx_test = np.where(months == unique_months[i + 1])[0]
            yield idx_train, idx_test

    def _get_times(self, X):
        if self.time_col == 'index':
            if not hasattr(X, "index"):
                raise ValueError("X must have a datetime index.")
            times = X.index
        else:
            if not isinstance(X, pd.DataFrame):
                raise ValueError("X must be a pandas DataFrame.")
            if self.time_col not in X.columns:
                raise ValueError("time_col not found in X.")
            times = X[self.time_col]

        if not pd.api.types.is_datetime64_any_dtype(times):
            raise ValueError("Time column must be datetime.")

        return pd.DatetimeIndex(times)
