from fastapi import APIRouter, HTTPException
from ...classification.naive_bayes import NaiveBayes
from ...classification.metrics import confusion_matrix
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

        if request.algorithm.type == AlgorithmType.NAIVE_BAYES:
            model = NaiveBayes()
        else:
            raise HTTPException(status_code=400, detail="Unsupported algorithm")

        # TODO: Implement actual splitting logic based on request.validation
        # For now, we maintain the existing behavior (Train on all, Test on all)
        
        if request.validation.type == ValidationType.K_FOLD:
            # Placeholder for k-fold logic
            pass 
            
        # Train on all, Test on all
        model.fit(X, y)
        predictions = model.predict(X)
        
        # Accuracy
        accuracy = np.mean(np.array(predictions) == np.array(y))
        
        # Confusion Matrix
        cm = confusion_matrix(predictions, y)
        
        return ClassificationResponse(
            dataset=request.dataset.value,
            accuracy=float(accuracy),
            mapping=mapping,
            num_samples=model.n_samples,
            num_features=model.n_features,
            confusion_matrix=cm
        )

    except Exception as e:
        print(f"Error training {request.dataset}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
