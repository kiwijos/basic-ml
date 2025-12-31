from pydantic import BaseModel, Field
from typing import Dict, List, Literal, Union
from enum import Enum

# --- Response Schemas ---

class MetricsResponse(BaseModel):
    accuracy: float

class SplitResultData(BaseModel):
    type: Literal["split"]
    metrics: MetricsResponse
    train_samples: int
    test_samples: int

class KFoldResultData(BaseModel):
    type: Literal["k_fold"]
    metrics: MetricsResponse
    std_accuracy: float
    fold_metrics: List[MetricsResponse]
    num_folds: int

class ConfusionMatrixData(BaseModel):
    matrix: List[List[int]]
    labels: List[str]

class ClassificationResponse(BaseModel):
    """Classification response schema."""
    dataset: str
    algorithm: str
    results: Union[SplitResultData, KFoldResultData] = Field(..., discriminator='type')
    confusion_matrix: ConfusionMatrixData
    num_features: int
    mapping: Dict[str, int]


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
