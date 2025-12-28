"""Protocol definitions for classification models."""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Classifier(Protocol):
    """Protocol for classification models.
    
    Any class implementing fit() and predict() methods
    can be used with the validation framework.
    """
    
    def fit(self, X: Any, y: Any) -> None:
        """Train the model on input data."""
        ...
    
    def predict(self, X: Any) -> Any:
        """Make predictions on input data."""
        ...

