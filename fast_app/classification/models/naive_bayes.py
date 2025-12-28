import numpy as np
from typing import Union, List
from ..validation.protocols import Classifier

class NaiveBayes(Classifier):
    def __init__(self):
        self.classes = None # class labels
        self.mean = {} # class_idx -> mean vector of each feature
        self.var = {} # class_idx -> variance vector of each feature
        self.priors = {} # class_idx -> prior probability
        self.n_samples = 0
        self.n_features = 0

    def fit(self, X: Union[List, np.ndarray], y: Union[List, np.ndarray]) -> None:
        """Trains the model on input examples X and labels y."""
        X_np = np.asarray(X)
        y_np = np.asarray(y)
        
        # Extract unique class labels
        self.classes = np.unique(y_np)

        # Get dimensions
        self.n_samples, self.n_features = X_np.shape
        
        # For each class...
        for c in self.classes:
            X_c = X_np[y_np == c] # extract samples belonging to the class
            self.mean[c] = X_c.mean(axis=0) # mean vector of each feature for class c
            self.var[c] = X_c.var(axis=0) # variance vector of each feature for class c
            self.priors[c] = X_c.shape[0] / self.n_samples # prior probability P(c)

    def predict(self, X: Union[List, np.ndarray]) -> Union[List, np.ndarray]:
        """
        Classifies examples X and returns a list of predictions.
        
        Args:
            X: List of input feature vectors to classify.

        Returns:
            List of predicted class labels.
        """
        X_np = np.asarray(X)
        y_pred = [self._predict_single(x) for x in X_np]
        return y_pred

    def _predict_single(self, x: np.ndarray) -> int:
        '''
        Predicts the class for a single example x,
        i.e. finds class with highest posterior P(c|x).
        
        Uses log probabilities to avoid numerical underflow.

        Args:
            x: Input feature vector.

        Returns:
            Predicted class label.
        '''
        posteriors = []

        for c in self.classes:
            prior = np.log(self.priors[c])
            class_conditional = np.sum(np.log(self._pdf(c, x)))
            posterior = prior + class_conditional
            posteriors.append(posterior)

        return self.classes[np.argmax(posteriors)]

    def _pdf(self, class_idx: int, x: np.ndarray) -> np.ndarray:
        '''
        Probability Density Function for Gaussian distribution.

        Args:
            class_idx: Class index.
            x: Input feature vector.
        
        Returns:
            Array with one probability density for each feature.
        '''
        mean = self.mean[class_idx]
        var = self.var[class_idx]
        numerator = np.exp(- (x - mean) ** 2 / (2 * var))
        denominator = np.sqrt(2 * np.pi * var)
        return numerator / denominator
