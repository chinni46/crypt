import os
import logging
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Union, Any
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class BaseModel(ABC):
    """
    Abstract base class for time series forecasting models.
    """
    
    def __init__(self, name: str = "base_model"):
        """
        Initialize the base model.
        
        Args:
            name: Name of the model
        """
        self.name = name
        self.model = None
        self.is_trained = False
        self.train_metrics = {}
        self.test_metrics = {}
        self.feature_importances_ = None
        self.params = {}
    
    @abstractmethod
    def fit(self, X: Union[pd.DataFrame, np.ndarray], 
            y: Optional[Union[pd.Series, np.ndarray]] = None, 
            **kwargs) -> 'BaseModel':
        """
        Train the model on the given data.
        
        Args:
            X: Feature matrix (n_samples, n_features) or time series data (n_samples,)
            y: Target values (n_samples,). If None, X is assumed to be a univariate time series.
            **kwargs: Additional arguments specific to the model.
            
        Returns:
            Self for method chaining.
        """
        pass
    
    @abstractmethod
    def predict(self, X: Union[pd.DataFrame, np.ndarray], 
               steps: int = 1, 
               **kwargs) -> np.ndarray:
        """
        Make predictions using the trained model.
        
        Args:
            X: Feature matrix (n_samples, n_features) or time series data (n_samples,).
               If None, makes predictions on the training data.
            steps: Number of time steps to forecast into the future.
            **kwargs: Additional arguments specific to the model.
            
        Returns:
            Array of predicted values.
        """
        pass
    
    def evaluate(self, y_true: Union[pd.Series, np.ndarray], 
                y_pred: Union[pd.Series, np.ndarray], 
                dataset_type: str = 'test') -> Dict[str, float]:
        """
        Evaluate the model's predictions against the true values.
        
        Args:
            y_true: True target values.
            y_pred: Predicted values.
            dataset_type: Type of dataset ('train' or 'test').
            
        Returns:
            Dictionary of evaluation metrics.
        """
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have the same length.")
        
        # Convert to numpy arrays if they're pandas objects
        y_true = y_true.values if hasattr(y_true, 'values') else y_true
        y_pred = y_pred.values if hasattr(y_pred, 'values') else y_pred
        
        # Calculate metrics
        metrics = {
            'mae': mean_absolute_error(y_true, y_pred),
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mape': mean_absolute_percentage_error(y_true, y_pred) * 100,  # as percentage
            'r2': r2_score(y_true, y_pred)
        }
        
        # Store metrics
        if dataset_type == 'train':
            self.train_metrics = metrics
        else:
            self.test_metrics = metrics
        
        return metrics
    
    def get_feature_importances(self) -> Optional[Dict[str, float]]:
        """
        Get feature importances if the model supports it.
        
        Returns:
            Dictionary of feature importances if available, None otherwise.
        """
        if self.feature_importances_ is not None:
            if hasattr(self, 'feature_names_in_'):
                return dict(zip(self.feature_names_in_, self.feature_importances_))
            return {'feature_importance': self.feature_importances_}
        return None
    
    def get_params(self) -> Dict[str, Any]:
        """
        Get the model's parameters.
        
        Returns:
            Dictionary of model parameters.
        """
        return self.params
    
    def set_params(self, **params) -> 'BaseModel':
        """
        Set the model's parameters.
        
        Args:
            **params: Model parameters to set.
            
        Returns:
            Self for method chaining.
        """
        self.params.update(params)
        return self
    
    def save(self, filepath: str):
        """
        Save the model to disk.
        
        Args:
            filepath: Path to save the model to.
        """
        import joblib
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the model
        joblib.dump({
            'model': self.model,
            'name': self.name,
            'is_trained': self.is_trained,
            'train_metrics': self.train_metrics,
            'test_metrics': self.test_metrics,
            'feature_importances': self.feature_importances_,
            'params': self.params
        }, filepath)
        
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'BaseModel':
        """
        Load a model from disk.
        
        Args:
            filepath: Path to load the model from.
            
        Returns:
            Loaded model instance.
        """
        import joblib
        
        # Load the model
        data = joblib.load(filepath)
        
        # Create a new instance
        instance = cls(name=data['name'])
        instance.model = data['model']
        instance.is_trained = data['is_trained']
        instance.train_metrics = data['train_metrics']
        instance.test_metrics = data['test_metrics']
        instance.feature_importances_ = data['feature_importances']
        instance.params = data['params']
        
        logger.info(f"Model loaded from {filepath}")
        return instance
    
    def __str__(self) -> str:
        """
        String representation of the model.
        """
        return f"{self.name}(params={self.params})"
