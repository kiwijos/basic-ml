import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
from functools import lru_cache

# fast_app/data/loader.py -> fast_app/data -> fast_app -> ASG040 -> data
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

@lru_cache(maxsize=4)
def _load_csv(file_path: str) -> pd.DataFrame:
    """Load CSV with caching. Uses string path for hashability."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset {path} not found")
    
    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"Dataset {path} is empty")

    return df


def encode_labels(y: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Encodes labels to zero indexed integers 0..N-1.

    Args:
        y: Array of labels (any type)
    
    Returns:
        Tuple of (encoded_labels, label_mapping)
    """
    # Convert to pandas Series for vectorized operations
    y_series = pd.Series(y).astype(str)
    
    # Get unique labels (sorted) and create mapping
    unique_labels = np.unique(y_series)
    mapping = {label: i for i, label in enumerate(unique_labels)}
    
    # Vectorized encoding using pandas map
    y_encoded = y_series.map(mapping).values

    return y_encoded, mapping

def _load_dataset(file_path: Path, name: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Load dataset from CSV file.
    
    Args:
        file_path: Path to CSV file
        name: Dataset name for error messages
    
    Returns:
        Tuple of (X, y, label_mapping)
    """
    df = _load_csv(str(file_path))
    
    if df.shape[1] < 2:
        raise ValueError(f"{name} dataset must have at least 2 columns")
    
    # Features: all columns except last
    X = df.iloc[:, :-1].values
    
    # Target: last column
    y_raw = df.iloc[:, -1].values
    y, mapping = encode_labels(y_raw)
    
    return X, y, mapping

def load_iris() -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Load Iris dataset.
    
    Returns:
        X: Feature matrix of shape (n_samples, 4)
        y: Target labels of shape (n_samples,)
        mapping: Dictionary mapping original labels to encoded integers
    """
    file_path = DATA_DIR / "iris" / "iris.csv"
    return _load_dataset(file_path, "Iris")

def load_banknote() -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Load Banknote Authentication dataset.
    
    Returns:
        X: Feature matrix of shape (n_samples, 4)
        y: Target labels of shape (n_samples,)
        mapping: Dictionary mapping original labels to encoded integers
    """
    file_path = DATA_DIR / "banknote_authentication" / "banknote_authentication.csv"
    return _load_dataset(file_path, "Banknote")
