import numpy as np
from typing import Union, List
from copy import deepcopy
from .protocols import Classifier

def crossval_predict(model: Classifier, X: Union[np.ndarray, List], y: Union[np.ndarray, List], k: int = 5, random_state: int = None) -> np.ndarray:
    """
    Generate cross-validated estimates for each input data point.
    
    The data is split into k folds. The model is trained on k-1 folds and 
    predictions are generated for the remaining fold. This process is repeated 
    for all k folds.
    
    Args:
        model: The classifier to use. Must implement fit() and predict().
        X: The feature matrix. Can be a list or numpy array.
        y: The target labels. Can be a list or numpy array.
        k: Number of folds. Defaults to 5.
        random_state: Seed for the random number generator.
        
    Returns:
        np.ndarray: The predicted class labels for each sample in X.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    
    if k < 2:
        raise ValueError("k must be at least 2")
        
    n_samples = X.shape[0]
    
    # Set random seed if provided
    if random_state is not None:
        np.random.seed(random_state)
        
    # Create shuffled indices
    indices = np.random.permutation(n_samples)
    
    # Calculate fold sizes
    fold_sizes = np.full(k, n_samples // k, dtype=int)
    fold_sizes[:n_samples % k] += 1
    
    # Initialize predictions array with same type as y
    # We use empty_like to preserve dtype (e.g. if y is strings or ints)
    predictions = np.empty_like(y)
    
    current = 0
    for fold_size in fold_sizes:
        start, stop = current, current + fold_size
        
        # Get indices for this fold
        test_indices = indices[start:stop]
        
        # Train indices are all indices except test_indices
        # We can construct this by concatenating the parts before and after the test block
        train_indices = np.concatenate([indices[:start], indices[stop:]])
        
        # Split data
        X_train, X_test = X[train_indices], X[test_indices]
        y_train = y[train_indices]
        
        # Clone model to ensure we start fresh for each fold
        fold_model = deepcopy(model)
        
        # Train
        fold_model.fit(X_train, y_train)
        
        # Predict
        y_pred = fold_model.predict(X_test)
        
        # Store predictions in the correct positions
        predictions[test_indices] = y_pred
        
        current = stop
        
    return predictions
