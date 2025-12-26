from fastapi import APIRouter, HTTPException, Query
from enum import Enum
from ...classification.naive_bayes import NaiveBayes
from ...classification.metrics import confusion_matrix
from ...data.loader import load_iris, load_banknote
from ..schemas.schemas import ClassificationResponse
import numpy as np

api_router = APIRouter(prefix="/classification", tags=["classification"])

class DatasetName(str, Enum):
    IRIS = "iris"
    BANKNOTE = "banknote"

@api_router.get("/train", response_model=ClassificationResponse)
def train_and_evaluate(dataset: DatasetName = Query(..., description="Dataset to train on")):
    '''
    Trains and evaluates a Naive Bayes classifier on the specified dataset.
    Args:
        dataset: DatasetName enum value specifying which dataset to use.
    Returns:
        ClassificationResponse containing dataset name, accuracy, mapping, and number of samples.
    '''
    try:
        if dataset == DatasetName.IRIS:
            X, y, mapping = load_iris()
        elif dataset == DatasetName.BANKNOTE:
            X, y, mapping = load_banknote()
        else:
            raise HTTPException(status_code=400, detail="Unsupported dataset")
        
        model = NaiveBayes()
        model.fit(X, y)
        
        predictions = model.predict(X)
        
        # Accuracy is the proportion of correct predictions
        accuracy = np.mean(np.array(predictions) == np.array(y))
        
        # Generate confusion matrix
        cm = confusion_matrix(predictions, y)
        
        return ClassificationResponse(
            dataset=dataset.value,
            accuracy=float(accuracy),
            mapping=mapping,
            num_samples=model.n_samples,
            num_features=model.n_features,
            confusion_matrix=cm
        )
    except Exception as e:
        print(f"Error training {dataset}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
