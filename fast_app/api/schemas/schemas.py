from pydantic import BaseModel, Field
from typing import Dict, List

class TrainingResponse(BaseModel):
    """Classification response schema."""
    dataset: str = Field(..., description="Name of the dataset used for classification")
    accuracy: float = Field(..., ge=0.0, le=1.0, description="Accuracy of the classification model")
    mapping: Dict[str, int] = Field(..., description="Mapping of class labels to class indices")
    num_samples: int = Field(..., ge=1, description="Number of samples evaluated")
    num_features: int = Field(..., ge=1, description="Number of features in the dataset")
    confusion_matrix: List[List[int]] = Field(..., description="Confusion matrix (Rows: Actual, Cols: Predicted)")

from enum import Enum
from typing import Literal, Union, Optional

# --- Enums ---
class DatasetName(str, Enum):
    IRIS = "iris"
    BANKNOTE = "banknote"

class AlgorithmType(str, Enum):
    NAIVE_BAYES = "naive_bayes"

class ValidationType(str, Enum):
    TRAIN_TEST_SPLIT = "split"
    K_FOLD = "k_fold"

# --- Validation Strategies ---
class TrainTestSplit(BaseModel):
    type: Literal[ValidationType.TRAIN_TEST_SPLIT]
    test_size: float = Field(0.2, ge=0.1, le=0.9, description="Fraction of data for testing")
    random_state: int = Field(42, description="Random seed for reproducibility")

class KFoldCrossValidation(BaseModel):
    type: Literal[ValidationType.K_FOLD]
    k: int = Field(5, ge=2, le=20, description="Number of folds")
    random_state: int = Field(42, description="Random seed for reproducibility")

# Union type for Validation
ValidationStrategy = Union[TrainTestSplit, KFoldCrossValidation]

# --- Algorithm Configs ---
class NaiveBayesConfig(BaseModel):
    type: Literal[AlgorithmType.NAIVE_BAYES]

# Union type for Algorithms
AlgorithmConfig = Union[NaiveBayesConfig]

# --- Main Request Body ---
class TrainingRequest(BaseModel):
    dataset: DatasetName
    algorithm: AlgorithmConfig = Field(..., discriminator='type')
    validation: ValidationStrategy = Field(..., discriminator='type')
