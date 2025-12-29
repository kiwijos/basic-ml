from abc import ABC, abstractmethod
from typing import Any, List, Tuple, Union
import numpy as np
from copy import deepcopy

from .protocols import Classifier
from .results import SingleSplitResult, KFoldResult
from .metrics import MetricsCalculator

class ValidationStrategy(ABC):
    """Abstract base class for validation strategies."""
    
    @abstractmethod
    def validate(self, model: Classifier, X: Union[np.ndarray, List], y: Union[np.ndarray, List]) -> Any:
        """
        Validate the model using this strategy.
        
        Args:
            model: Model instance with fit() and predict() methods
            X: Feature matrix
            y: Target labels
        
        Returns:
            Validation results (type depends on strategy)
        """
        pass


class TrainTestSplitStrategy(ValidationStrategy):
    """Train-test split validation strategy."""
    
    def __init__(self, test_size: float = 0.2, random_state: int = None):
        """
        Initialize train-test split strategy.
        
        Args:
            test_size: Proportion of dataset for testing (0.0 to 1.0)
            random_state: Random seed for reproducibility
        """
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        
        self.test_size = test_size
        self.random_state = random_state
    
    def _split_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train and test sets."""
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        n_samples = X.shape[0]
        n_test = int(n_samples * self.test_size)
        
        indices = np.random.permutation(n_samples)
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]
        
        return X[train_indices], X[test_indices], y[train_indices], y[test_indices]
    
    def validate(self, model: Classifier, X: Union[np.ndarray, List], y: Union[np.ndarray, List]) -> SingleSplitResult:
        """
        Perform train-test split validation.
        
        Returns:
            SingleSplitResult containing metrics and predictions
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        # Split the data
        X_train, X_test, y_train, y_test = self._split_data(X, y)
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = MetricsCalculator.calculate_all_metrics(y_test, y_pred)
        
        return SingleSplitResult(
            metrics=metrics,
            train_size=len(y_train),
            test_size=len(y_test),
            predictions=y_pred,
            y_test=y_test
        )


class KFoldStrategy(ValidationStrategy):
    """K-fold cross-validation strategy."""
    
    def __init__(self, k: int = 5, random_state: int = None):
        """
        Initialize k-fold cross-validation strategy.
        
        Args:
            k: Number of folds
            random_state: Random seed for reproducibility
        """
        if k < 2:
            raise ValueError("k must be at least 2")
        
        self.k = k
        self.random_state = random_state
    
    def _create_folds(self, n_samples: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create fold indices.
        
        Returns:
            List of (train_indices, test_indices) tuples
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        indices = np.random.permutation(n_samples)
        fold_sizes = np.full(self.k, n_samples // self.k, dtype=int)
        fold_sizes[:n_samples % self.k] += 1
        
        folds = []
        current = 0
        for fold_size in fold_sizes:
            start, stop = current, current + fold_size
            test_indices = indices[start:stop]
            train_indices = np.concatenate([indices[:start], indices[stop:]])
            folds.append((train_indices, test_indices))
            current = stop
        
        return folds
    
    def validate(self, model: Classifier, X: Union[np.ndarray, List], y: Union[np.ndarray, List]) -> KFoldResult:
        """
        Perform k-fold cross-validation.
        
        Returns:
            KFoldResult containing metrics from all folds
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        n_samples = X.shape[0]
        folds = self._create_folds(n_samples)
        
        fold_metrics = []
        all_predictions = []
        all_y_true = []
        
        for fold_idx, (train_indices, test_indices) in enumerate(folds):
            # Split data for this fold
            X_train, X_test = X[train_indices], X[test_indices]
            y_train, y_test = y[train_indices], y[test_indices]
            
            # Create a fresh model instance for each fold
            # This is important to avoid contamination between folds
            fold_model = deepcopy(model)
            
            # Train and predict
            fold_model.fit(X_train, y_train)
            y_pred = fold_model.predict(X_test)
            
            # Calculate metrics for this fold
            metrics = MetricsCalculator.calculate_all_metrics(y_test, y_pred)
            fold_metrics.append(metrics)
            
            all_predictions.append(y_pred)
            all_y_true.append(y_test)
        
        # Aggregate results across folds
        accuracies = [m.accuracy for m in fold_metrics]
        
        return KFoldResult(
            fold_metrics=fold_metrics,
            mean_accuracy=np.mean(accuracies),
            std_accuracy=np.std(accuracies),
            all_predictions=all_predictions,
            all_y_true=all_y_true
        )
