from fastapi import APIRouter, HTTPException
from ...classification.models.naive_bayes import NaiveBayes
from ...classification.validation import (
    TrainTestSplitStrategy, 
    KFoldStrategy, 
    ModelValidator, 
    SingleSplitResult, 
    KFoldResult,
    MetricsCalculator
)
from ...data.loader import load_iris, load_banknote
from ..schemas.schemas import (
    ClassificationResponse, 
    TrainingRequest, 
    DatasetName, 
    AlgorithmType, 
    ValidationType
)
import numpy as np

api_router = APIRouter(prefix="/classification", tags=["classification"])

@api_router.post("/train", response_model=ClassificationResponse)
def train_and_evaluate(request: TrainingRequest):
    '''
    Trains and evaluates a classifier based on the provided configuration.
    '''
    try:
        if request.dataset == DatasetName.IRIS:
            X, y, mapping = load_iris()
        elif request.dataset == DatasetName.BANKNOTE:
            X, y, mapping = load_banknote()
        else:
            raise HTTPException(status_code=400, detail="Unsupported dataset")
        
        # Convert to numpy arrays for easier indexing
        X = np.array(X)
        y = np.array(y)

        # Select Algorithm
        if request.algorithm.type == AlgorithmType.NAIVE_BAYES:
            model = NaiveBayes()
        else:
            raise HTTPException(status_code=400, detail="Unsupported algorithm")

        # Select Validation Strategy
        if request.validation.type == ValidationType.TRAIN_TEST_SPLIT:
            strategy = TrainTestSplitStrategy(
                test_size=request.validation.test_size,
                random_state=request.validation.random_state
            )
        elif request.validation.type == ValidationType.K_FOLD:
            strategy = KFoldStrategy(
                k=request.validation.k,
                random_state=request.validation.random_state
            )
        else:
            raise HTTPException(status_code=400, detail="Unsupported validation type")

        # Execute Validation
        validator = ModelValidator(model, strategy)
        result = validator.validate(X, y)
            
        # Process Results
        labels = [k for k, v in sorted(mapping.items(), key=lambda item: item[1])]
        
        if isinstance(result, SingleSplitResult):
            return ClassificationResponse(
                dataset=request.dataset.value,
                algorithm=request.algorithm.type.value,
                results={
                    "type": "split",
                    "metrics": {
                        "accuracy": result.metrics.accuracy
                    },
                    "train_samples": result.train_size,
                    "test_samples": result.test_size
                },
                confusion_matrix={
                    "matrix": result.metrics.confusion_matrix.tolist(),
                    "labels": labels
                },
                num_features=X.shape[1],
                mapping=mapping
            )
            
        elif isinstance(result, KFoldResult):
            # Concatenate all predictions to get a global confusion matrix
            all_preds = np.concatenate(result.all_predictions)
            all_true = np.concatenate(result.all_y_true)
            cm = MetricsCalculator.confusion_matrix(all_true, all_preds).tolist()
            
            return ClassificationResponse(
                dataset=request.dataset.value,
                algorithm=request.algorithm.type.value,
                results={
                    "type": "k_fold",
                    "metrics": {
                        "accuracy": result.mean_accuracy
                    },
                    "std_accuracy": result.std_accuracy,
                    "fold_metrics": [{"accuracy": m.accuracy} for m in result.fold_metrics],
                    "num_folds": len(result.fold_metrics)
                },
                confusion_matrix={
                    "matrix": cm,
                    "labels": labels
                },
                num_features=X.shape[1],
                mapping=mapping
            )
        
        raise HTTPException(status_code=500, detail="Unknown result type")

    except Exception as e:
        print(f"Error training {request.dataset}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
