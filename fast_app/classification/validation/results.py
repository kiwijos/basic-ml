from dataclasses import dataclass
from typing import List
import numpy as np

@dataclass
class Metrics:
    """Container for classification metrics."""
    accuracy: float
    confusion_matrix: np.ndarray = None


@dataclass
class SingleSplitResult:
    """Results from a single train-test split."""
    metrics: Metrics
    train_size: int
    test_size: int
    predictions: np.ndarray
    y_test: np.ndarray


@dataclass
class KFoldResult:
    """Results from k-fold cross-validation."""
    fold_metrics: List[Metrics]
    mean_accuracy: float
    std_accuracy: float
    all_predictions: List[np.ndarray] = None
    all_y_true: List[np.ndarray] = None
