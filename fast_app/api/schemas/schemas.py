from pydantic import BaseModel, Field
from typing import Dict, List

class ClassificationResponse(BaseModel):
    """Classification response schema."""
    dataset: str = Field(..., description="Name of the dataset used for classification")
    accuracy: float = Field(..., ge=0.0, le=1.0, description="Accuracy of the classification model")
    mapping: Dict[str, int] = Field(..., description="Mapping of class labels to class indices")
    num_samples: int = Field(..., ge=1, description="Number of samples evaluated")
    num_features: int = Field(..., ge=1, description="Number of features in the dataset")
    confusion_matrix: List[List[int]] = Field(..., description="Confusion matrix (Rows: Actual, Cols: Predicted)")
