# Import key classes for convenient access
from .protocols import Classifier
from .results import Metrics, SingleSplitResult, KFoldResult
from .metrics import MetricsCalculator
from .strategies import (
    ValidationStrategy,
    TrainTestSplitStrategy,
    KFoldStrategy
)
from .validator import ModelValidator
from .crossval import crossval_predict

# Define public API
__all__ = [
    # Protocols
    'Classifier',
    
    # Results
    'Metrics',
    'SingleSplitResult',
    'KFoldResult',
    
    # Metrics
    'MetricsCalculator',
    
    # Strategies
    'ValidationStrategy',
    'TrainTestSplitStrategy',
    'KFoldStrategy',
    
    # Validator
    'ModelValidator',
    
    # Functions
    'crossval_predict',
]