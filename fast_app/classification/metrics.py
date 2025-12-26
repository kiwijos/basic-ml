import numpy as np

def confusion_matrix(preds: list[int], y: list[int]) -> list[list[int]]:
    """
    Generates a confusion matrix
    
    Returns:
        Integer matrix.
        Rows: Actual class
        Cols: Predicted class
    """
    y_true = np.array(y)
    y_pred = np.array(preds)
    
    if len(y_true) == 0:
        return []
        
    n_classes = max(np.max(y_true), np.max(y_pred)) + 1
    
    # Initialize matrix
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    
    # Fill matrix
    for true, pred in zip(y_true, y_pred):
        matrix[true][pred] += 1
        
    return matrix.tolist()
