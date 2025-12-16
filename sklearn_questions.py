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
        """Fitting function.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data to train the model.
        y : ndarray, shape (n_samples,)
            Labels associated with the training data.

        Returns
        -------
        self : instance of KNearestNeighbors
            The current instance of the classifier
        """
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
        """Predict function.

        Parameters
        ----------
        X : ndarray, shape (n_test_samples, n_features)
            Data to predict on.

        Returns
        -------
        y : ndarray, shape (n_test_samples,)
            Predicted class labels for each test data sample.
        """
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
        """Calculate the score of the prediction.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data to score on.
        y : ndarray, shape (n_samples,)
            target values.

        Returns
        ----------
        score : float
            Accuracy of the model computed for the (X, y) pairs.
        """
        X, y = validate_data(self, X, y, reset=False)
        y_pred = self.predict(X)
        return float(np.mean(y_pred == y))


class MonthlySplit(BaseCrossValidator):
    """CrossValidator based on monthly split.

    Split data based on the given `time_col` (or default to index). Each split
    corresponds to one month of data for the training and the next month of
    data for the test.

    Parameters
    ----------
    time_col : str, defaults to 'index'
        Column of the input DataFrame that will be used to split the data. This
        column should be of type datetime. If split is called with a DataFrame
        for which this column is not a datetime, it will raise a ValueError.
        To use the index as column just set `time_col` to `'index'`.
    """

    def __init__(self, time_col='index'):  # noqa: D107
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
