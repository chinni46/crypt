from typing import Dict, Type, Any, Optional, Union
import importlib
import logging
from pathlib import Path
import json

from .base_model import BaseModel
from .arima_model import ARIMAModel
from .lstm_model import LSTMModel
from .prophet_model import ProphetModel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Registry of available models
MODEL_REGISTRY = {
    'arima': ARIMAModel,
    'lstm': LSTMModel,
    'prophet': ProphetModel
}

class ModelFactory:
    """
    Factory class for creating and managing forecasting models.
    """
    
    @staticmethod
    def get_available_models() -> list:
        """
        Get a list of available model types.
        
        Returns:
            List of available model type names.
        """
        return list(MODEL_REGISTRY.keys())
    
    @staticmethod
    def create_model(model_type: str, **kwargs) -> BaseModel:
        """
        Create a new model instance.
        
        Args:
            model_type: Type of model to create ('arima', 'lstm', 'prophet').
            **kwargs: Additional arguments to pass to the model constructor.
            
        Returns:
            An instance of the specified model type.
            
        Raises:
            ValueError: If the model type is not supported.
        """
        model_class = MODEL_REGISTRY.get(model_type.lower())
        if model_class is None:
            raise ValueError(f"Unsupported model type: {model_type}. "
                           f"Available types: {list(MODEL_REGISTRY.keys())}")
        
        logger.info(f"Creating {model_type.upper()} model with parameters: {kwargs}")
        return model_class(**kwargs)
    
    @staticmethod
    def create_model_from_config(config: Dict[str, Any]) -> BaseModel:
        """
        Create a model from a configuration dictionary.
        
        Args:
            config: Dictionary containing model configuration.
                   Must include a 'model_type' key.
                   
        Returns:
            An instance of the specified model type with the given configuration.
            
        Example:
            config = {
                'model_type': 'arima',
                'order': (1, 1, 1),
                'seasonal_order': (0, 0, 0, 0)
            }
            model = ModelFactory.create_model_from_config(config)
        """
        if 'model_type' not in config:
            raise ValueError("Configuration must include 'model_type' key.")
        
        model_type = config.pop('model_type')
        return ModelFactory.create_model(model_type, **config)
    
    @staticmethod
    def load_model(filepath: str) -> BaseModel:
        """
        Load a saved model from disk.
        
        Args:
            filepath: Path to the saved model file.
            
        Returns:
            The loaded model instance.
            
        Raises:
            FileNotFoundError: If the model file does not exist.
            ValueError: If the model type is not supported.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            # Try with common extensions
            for ext in ['', '.pkl', '.joblib', '.h5', '.json']:
                test_path = Path(f"{filepath}{ext}")
                if test_path.exists():
                    filepath = test_path
                    break
            else:
                raise FileNotFoundError(f"Model file not found: {filepath}")
        
        # Determine model type from file extension or content
        if filepath.suffix in ['.pkl', '.joblib']:
            # Likely a scikit-learn or joblib-saved model
            import joblib
            model_data = joblib.load(filepath)
            
            if isinstance(model_data, dict) and 'model_type' in model_data:
                # Custom model format with metadata
                model_type = model_data['model_type']
                model_class = MODEL_REGISTRY.get(model_type.lower())
                if model_class is None:
                    raise ValueError(f"Unsupported model type in file: {model_type}")
                
                model = model_class()
                for key, value in model_data.items():
                    if key != 'model_type':
                        setattr(model, key, value)
                return model
            else:
                # Try to determine model type from the loaded object
                for model_type, model_class in MODEL_REGISTRY.items():
                    if isinstance(model_data, model_class):
                        return model_data
                
                # If we get here, we couldn't determine the model type
                raise ValueError("Could not determine model type from file. "
                               "The file may be corrupted or in an unsupported format.")
        
        elif filepath.suffix == '.h5':
            # Likely a Keras model
            model = LSTMModel()
            return model.load(str(filepath))
        
        elif filepath.suffix == '.json':
            # Likely a Prophet model or other JSON-serialized model
            with open(filepath, 'r') as f:
                model_data = json.load(f)
            
            if 'model_type' in model_data:
                model_type = model_data['model_type']
                model_class = MODEL_REGISTRY.get(model_type.lower())
                if model_class is None:
                    raise ValueError(f"Unsupported model type in file: {model_type}")
                
                return model_class.load(str(filepath))
            else:
                # Try to load as a Prophet model
                try:
                    model = ProphetModel()
                    return model.load(str(filepath))
                except Exception as e:
                    raise ValueError("Could not load model from JSON file. "
                                   "The file may be corrupted or in an unsupported format.") from e
        
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")
    
    @staticmethod
    def create_ensemble(models_config: list, ensemble_type: str = 'average') -> 'EnsembleModel':
        """
        Create an ensemble of models.
        
        Args:
            models_config: List of model configurations (dicts with 'model_type' and parameters).
            ensemble_type: Type of ensemble ('average', 'weighted_average', 'stacking').
            
        Returns:
            An EnsembleModel instance.
        """
        models = []
        for config in models_config:
            models.append(ModelFactory.create_model_from_config(config))
        
        return EnsembleModel(models=models, ensemble_type=ensemble_type)


class EnsembleModel(BaseModel):
    """
    Ensemble model that combines predictions from multiple models.
    """
    
    def __init__(self, models: list, ensemble_type: str = 'average'):
        """
        Initialize the ensemble model.
        
        Args:
            models: List of model instances to include in the ensemble.
            ensemble_type: Type of ensemble to use:
                         - 'average': Simple average of predictions
                         - 'weighted_average': Weighted average of predictions
                         - 'stacking': Use a meta-model to combine predictions (not implemented)
        """
        super().__init__(name=f"Ensemble_{ensemble_type}")
        
        self.models = models
        self.ensemble_type = ensemble_type
        self.weights = None
        self.meta_model = None
        
        # Set default weights for weighted average
        if ensemble_type == 'weighted_average' and self.weights is None:
            self.weights = [1.0 / len(models)] * len(models)
    
    def fit(self, X, y=None, **kwargs):
        """
        Fit all models in the ensemble.
        
        Args:
            X: Input features.
            y: Target values.
            **kwargs: Additional arguments to pass to the fit method of each model.
            
        Returns:
            Self for method chaining.
        """
        for model in self.models:
            model.fit(X, y, **kwargs)
        
        self.is_trained = all(model.is_trained for model in self.models)
        return self
    
    def predict(self, X, **kwargs):
        """
        Make predictions using the ensemble.
        
        Args:
            X: Input features.
            **kwargs: Additional arguments to pass to the predict method of each model.
            
        Returns:
            Ensemble predictions.
        """
        if not self.is_trained:
            raise RuntimeError("Models have not been fitted. Call fit() first.")
        
        # Get predictions from all models
        predictions = [model.predict(X, **kwargs) for model in self.models]
        
        # Combine predictions based on ensemble type
        if self.ensemble_type == 'average':
            return np.mean(predictions, axis=0)
        elif self.ensemble_type == 'weighted_average':
            if self.weights is None:
                self.weights = [1.0 / len(predictions)] * len(predictions)
            return np.average(predictions, axis=0, weights=self.weights)
        elif self.ensemble_type == 'stacking':
            if self.meta_model is None:
                raise RuntimeError("Meta-model has not been trained. Call fit_meta_model() first.")
            
            # Stack predictions horizontally to form feature matrix for meta-model
            X_meta = np.column_stack(predictions)
            
            # Make predictions using the meta-model
            return self.meta_model.predict(X_meta)
        else:
            raise ValueError(f"Unsupported ensemble type: {self.ensemble_type}")
    
    def fit_meta_model(self, X, y, meta_model=None, **kwargs):
        """
        Fit a meta-model for stacking.
        
        Args:
            X: Input features for training the meta-model.
            y: Target values for training the meta-model.
            meta_model: The meta-model to use. If None, a default model will be used.
            **kwargs: Additional arguments to pass to the meta-model's fit method.
            
        Returns:
            Self for method chaining.
        """
        if self.ensemble_type != 'stacking':
            logger.warning("fit_meta_model() is only applicable for stacking ensembles. "
                         "Setting ensemble_type to 'stacking'.")
            self.ensemble_type = 'stacking'
        
        # Get predictions from all models
        predictions = [model.predict(X, **kwargs) for model in self.models]
        
        # Stack predictions horizontally to form feature matrix for meta-model
        X_meta = np.column_stack(predictions)
        
        # Use the provided meta-model or create a default one
        if meta_model is None:
            from sklearn.linear_model import LinearRegression
            meta_model = LinearRegression()
        
        # Fit the meta-model
        self.meta_model = meta_model
        self.meta_model.fit(X_meta, y, **kwargs)
        
        return self
    
    def evaluate(self, X, y, **kwargs):
        """
        Evaluate the ensemble on the given data.
        
        Args:
            X: Input features.
            y: True target values.
            **kwargs: Additional arguments to pass to the evaluate method.
            
        Returns:
            Dictionary of evaluation metrics.
        """
        y_pred = self.predict(X, **kwargs)
        return self._calculate_metrics(y, y_pred)
    
    def save(self, filepath):
        """
        Save the ensemble model to disk.
        
        Args:
            filepath: Path to save the model to.
        """
        import joblib
        
        # Create directory if it doesn't exist
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Prepare model data
        model_data = {
            'model_type': 'ensemble',
            'ensemble_type': self.ensemble_type,
            'weights': self.weights,
            'models': []
        }
        
        # Save each model in the ensemble
        for i, model in enumerate(self.models):
            model_path = f"{filepath}_model_{i}"
            model.save(model_path)
            model_data['models'].append({
                'model_type': model.name.lower(),
                'path': model_path
            })
        
        # Save meta-model if it exists
        if self.meta_model is not None:
            meta_model_path = f"{filepath}_meta"
            joblib.dump(self.meta_model, meta_model_path)
            model_data['meta_model_path'] = meta_model_path
        
        # Save the ensemble configuration
        with open(f"{filepath}_config.json", 'w') as f:
            json.dump(model_data, f)
        
        logger.info(f"Ensemble model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath):
        """
        Load an ensemble model from disk.
        
        Args:
            filepath: Path to load the model from.
            
        Returns:
            The loaded ensemble model.
        """
        import json
        
        # Load the configuration
        with open(f"{filepath}_config.json", 'r') as f:
            model_data = json.load(f)
        
        # Load each model in the ensemble
        models = []
        for model_info in model_data['models']:
            model = ModelFactory.load_model(model_info['path'])
            models.append(model)
        
        # Create the ensemble
        ensemble = cls(models=models, ensemble_type=model_data['ensemble_type'])
        ensemble.weights = model_data.get('weights')
        
        # Load the meta-model if it exists
        if 'meta_model_path' in model_data:
            import joblib
            ensemble.meta_model = joblib.load(model_data['meta_model_path'])
        
        return ensemble
