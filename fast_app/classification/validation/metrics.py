import numpy as np
from typing import Union, List
from .results import Metrics

class MetricsCalculator:
    """Utility class for calculating classification metrics.
    
    All methods are static and can be called without instantiation.
    """
    
    @staticmethod
    def accuracy(y_true: Union[np.ndarray, List], y_pred: Union[np.ndarray, List]) -> float:
        """Calculate accuracy score.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        
        Returns:
            Accuracy as a float between 0 and 1
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        return np.mean(y_true == y_pred)
    
    @staticmethod
    def confusion_matrix(y_true: Union[np.ndarray, List], y_pred: Union[np.ndarray, List]) -> np.ndarray:
        """Generate confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        
        Returns:
            Square confusion matrix where entry [i, j] represents
            samples with true label i predicted as label j
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        classes = np.unique(np.concatenate([y_true, y_pred]))
        n_classes = len(classes)
        matrix = np.zeros((n_classes, n_classes), dtype=int)
        
        label_to_idx = {label: idx for idx, label in enumerate(classes)}
        y_true_idx = np.array([label_to_idx[label] for label in y_true])
        y_pred_idx = np.array([label_to_idx[label] for label in y_pred])
        
        for i in range(n_classes):
            mask = (y_true_idx == i)
            matrix[i] = np.bincount(y_pred_idx[mask], minlength=n_classes)
        
        return matrix
    
    @staticmethod
    def calculate_all_metrics(y_true: Union[np.ndarray, List], y_pred: Union[np.ndarray, List]) -> Metrics:
        """Calculate all available metrics."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        
        accuracy = MetricsCalculator.accuracy(y_true, y_pred)
        cm = MetricsCalculator.confusion_matrix(y_true, y_pred)
        
        return Metrics(
            accuracy=accuracy,
            confusion_matrix=cm
        )
