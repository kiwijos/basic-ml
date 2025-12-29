from typing import Any, Union, List
import numpy as np
from .protocols import Classifier
from .strategies import ValidationStrategy

class ModelValidator:
    """Orchestrator for model validation using different strategies."""
    
    def __init__(self, model: Classifier, strategy: ValidationStrategy):
        """
        Initialize validator.
        
        Args:
            model: Model instance with fit() and predict() methods
            strategy: Validation strategy to use
        """
        self.model = model
        self.strategy = strategy
    
    def validate(self, X: Union[np.ndarray, List], y: Union[np.ndarray, List]) -> Any:
        """
        Validate the model using the configured strategy.
        
        Args:
            X: Feature matrix
            y: Target labels
        
        Returns:
            Validation results (type depends on strategy)
        """
        return self.strategy.validate(self.model, X, y)
    
    def set_strategy(self, strategy: ValidationStrategy):
        """Change the validation strategy."""
        self.strategy = strategy
