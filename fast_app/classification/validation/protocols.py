from typing import Any, Protocol, runtime_checkable

@runtime_checkable
class Classifier(Protocol):
    """Protocol for classification models."""
    def fit(self, X: Any, y: Any) -> None: ...
    def predict(self, X: Any) -> Any: ...
