import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Union, Optional, Any, Callable
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    TimeSeriesSplit
)
from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical
import warnings
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')

class HyperparameterTuner:
    """
    A class for hyperparameter tuning of time series models.
    Supports grid search, random search, and Bayesian optimization.
    """
    
    def __init__(self, 
                 model: Any,
                 param_grid: Dict[str, List[Any]],
                 cv_splits: int = 5,
                 scoring: str = 'neg_mean_squared_error',
                 n_jobs: int = -1,
                 random_state: int = 42,
                 verbose: int = 1):
        """
        Initialize the hyperparameter tuner.
        
        Args:
            model: Model instance to tune.
            param_grid: Dictionary with parameter names as keys and lists of parameter settings.
            cv_splits: Number of cross-validation splits.
            scoring: Scoring metric to optimize.
            n_jobs: Number of jobs to run in parallel.
            random_state: Random seed for reproducibility.
            verbose: Verbosity level.
        """
        self.model = model
        self.param_grid = param_grid
        self.cv_splits = cv_splits
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.best_params_ = None
        self.best_score_ = None
        self.cv_results_ = None
        self.best_estimator_ = None
    
    def grid_search(self, 
                   X: np.ndarray, 
                   y: np.ndarray,
                   refit: bool = True) -> Dict[str, Any]:
        """
        Perform grid search over specified parameter values.
        
        Args:
            X: Training data.
            y: Target values.
            refit: Whether to refit the best estimator on the entire dataset.
            
        Returns:
            Dictionary with tuning results.
        """
        logger.info("Starting grid search...")
        
        # Create time series cross-validator
        tscv = TimeSeriesSplit(n_splits=self.cv_splits)
        
        # Initialize grid search
        grid_search = GridSearchCV(
            estimator=self.model,
            param_grid=self.param_grid,
            cv=tscv,
            scoring=self.scoring,
            n_jobs=self.n_jobs,
            refit=refit,
            verbose=self.verbose,
            return_train_score=True
        )
        
        # Perform grid search
        grid_search.fit(X, y)
        
        # Store results
        self.best_params_ = grid_search.best_params_
        self.best_score_ = grid_search.best_score_
        self.cv_results_ = pd.DataFrame(grid_search.cv_results_)
        self.best_estimator_ = grid_search.best_estimator_
        
        logger.info(f"Best parameters: {self.best_params_}")
        logger.info(f"Best {self.scoring}: {self.best_score_:.4f}")
        
        return {
            'best_params': self.best_params_,
            'best_score': self.best_score_,
            'cv_results': self.cv_results_,
            'best_estimator': self.best_estimator_
        }
    
    def random_search(self, 
                     X: np.ndarray, 
                     y: np.ndarray,
                     n_iter: int = 10,
                     refit: bool = True) -> Dict[str, Any]:
        """
        Perform randomized search over parameter distributions.
        
        Args:
            X: Training data.
            y: Target values.
            n_iter: Number of parameter settings that are sampled.
            refit: Whether to refit the best estimator on the entire dataset.
            
        Returns:
            Dictionary with tuning results.
        """
        logger.info("Starting random search...")
        
        # Create time series cross-validator
        tscv = TimeSeriesSplit(n_splits=self.cv_splits)
        
        # Initialize random search
        random_search = RandomizedSearchCV(
            estimator=self.model,
            param_distributions=self.param_grid,
            n_iter=n_iter,
            cv=tscv,
            scoring=self.scoring,
            n_jobs=self.n_jobs,
            refit=refit,
            random_state=self.random_state,
            verbose=self.verbose,
            return_train_score=True
        )
        
        # Perform random search
        random_search.fit(X, y)
        
        # Store results
        self.best_params_ = random_search.best_params_
        self.best_score_ = random_search.best_score_
        self.cv_results_ = pd.DataFrame(random_search.cv_results_)
        self.best_estimator_ = random_search.best_estimator_
        
        logger.info(f"Best parameters: {self.best_params_}")
        logger.info(f"Best {self.scoring}: {self.best_score_:.4f}")
        
        return {
            'best_params': self.best_params_,
            'best_score': self.best_score_,
            'cv_results': self.cv_results_,
            'best_estimator': self.best_estimator_
        }
    
    def bayesian_optimization(self,
                            X: np.ndarray,
                            y: np.ndarray,
                            search_spaces: Dict[str, Any],
                            n_iter: int = 50,
                            n_points: int = 1,
                            n_jobs: int = 1,
                            refit: bool = True) -> Dict[str, Any]:
        """
        Perform Bayesian optimization over hyperparameters.
        
        Args:
            X: Training data.
            y: Target values.
            search_spaces: Dictionary with parameter names and their search spaces.
                         Should use skopt.space classes (Real, Integer, Categorical).
            n_iter: Number of iterations of optimization.
            n_points: Number of points to evaluate in parallel.
            n_jobs: Number of jobs to run in parallel.
            refit: Whether to refit the best estimator on the entire dataset.
            
        Returns:
            Dictionary with tuning results.
        """
        logger.info("Starting Bayesian optimization...")
        
        # Create time series cross-validator
        tscv = TimeSeriesSplit(n_splits=self.cv_splits)
        
        # Initialize Bayesian optimization
        bayes_search = BayesSearchCV(
            estimator=self.model,
            search_spaces=search_spaces,
            n_iter=n_iter,
            cv=tscv,
            scoring=self.scoring,
            n_jobs=n_jobs,
            n_points=n_points,
            refit=refit,
            random_state=self.random_state,
            verbose=self.verbose,
            return_train_score=True
        )
        
        # Perform Bayesian optimization
        bayes_search.fit(X, y)
        
        # Store results
        self.best_params_ = bayes_search.best_params_
        self.best_score_ = bayes_search.best_score_
        self.cv_results_ = pd.DataFrame(bayes_search.cv_results_)
        self.best_estimator_ = bayes_search.best_estimator_
        
        logger.info(f"Best parameters: {self.best_params_}")
        logger.info(f"Best {self.scoring}: {self.best_score_:.4f}")
        
        return {
            'best_params': self.best_params_,
            'best_score': self.best_score_,
            'cv_results': self.cv_results_,
            'best_estimator': self.best_estimator_
        }
    
    def get_best_params(self) -> Dict[str, Any]:
        """
        Get the best parameters found during tuning.
        
        Returns:
            Dictionary of best parameters.
        """
        if self.best_params_ is None:
            raise RuntimeError("No tuning has been performed yet.")
        return self.best_params_
    
    def get_best_score(self) -> float:
        """
        Get the best score found during tuning.
        
        Returns:
            Best score.
        """
        if self.best_score_ is None:
            raise RuntimeError("No tuning has been performed yet.")
        return self.best_score_
    
    def get_best_estimator(self) -> Any:
        """
        Get the best estimator found during tuning.
        
        Returns:
            Best estimator.
        """
        if self.best_estimator_ is None:
            raise RuntimeError("No tuning has been performed yet.")
        return self.best_estimator_
    
    def get_cv_results(self) -> pd.DataFrame:
        """
        Get cross-validation results.
        
        Returns:
            DataFrame with cross-validation results.
        """
        if self.cv_results_ is None:
            raise RuntimeError("No tuning has been performed yet.")
        return self.cv_results_


def create_search_space(model_type: str) -> Dict[str, Any]:
    """
    Create a search space for hyperparameter tuning based on model type.
    
    Args:
        model_type: Type of model ('arima', 'lstm', 'prophet').
        
    Returns:
        Dictionary with parameter search spaces.
    """
    if model_type.lower() == 'arima':
        return {
            'order': [(p, d, q) 
                     for p in range(0, 3) 
                     for d in range(0, 2) 
                     for q in range(0, 3)],
            'seasonal_order': [(0, 0, 0, 0), (0, 1, 1, 7), (1, 1, 1, 7)],
            'trend': ['n', 'c', 't', 'ct'],
            'with_intercept': [True, False],
            'enforce_stationarity': [True, False],
            'enforce_invertibility': [True, False]
        }
    
    elif model_type.lower() == 'lstm':
        return {
            'units': [32, 64, 128, 256],
            'num_layers': [1, 2, 3],
            'dropout': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            'recurrent_dropout': [0.0, 0.1, 0.2, 0.3],
            'learning_rate': [0.001, 0.003, 0.01, 0.03, 0.1],
            'batch_size': [16, 32, 64, 128],
            'epochs': [50, 100, 200],
            'optimizer': ['adam', 'rmsprop', 'sgd']
        }
    
    elif model_type.lower() == 'prophet':
        return {
            'changepoint_prior_scale': [0.001, 0.01, 0.1, 0.5, 1.0],
            'seasonality_prior_scale': [0.01, 0.1, 1.0, 10.0],
            'holidays_prior_scale': [0.01, 0.1, 1.0, 10.0],
            'seasonality_mode': ['additive', 'multiplicative'],
            'changepoint_range': [0.8, 0.9, 0.95],
            'n_changepoints': [10, 20, 30, 50],
            'yearly_seasonality': [True, False, 'auto'],
            'weekly_seasonality': [True, False, 'auto'],
            'daily_seasonality': [True, False, 'auto']
        }
    
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def create_bayesian_search_space(model_type: str) -> Dict[str, Any]:
    """
    Create a Bayesian search space for hyperparameter tuning.
    
    Args:
        model_type: Type of model ('arima', 'lstm', 'prophet').
        
    Returns:
        List of search spaces for Bayesian optimization.
    """
    if model_type.lower() == 'arima':
        return [
            # ARIMA order (p, d, q)
            {'order': [(p, d, q) 
                      for p in range(0, 4) 
                      for d in range(0, 3) 
                      for q in range(0, 4)]},
            
            # Seasonal order (P, D, Q, s)
            {'seasonal_order': [(0, 0, 0, 0), (0, 1, 1, 7), (1, 1, 1, 7)]},
            
            # Other parameters
            {'trend': Categorical(['n', 'c', 't', 'ct'])},
            {'with_intercept': Categorical([True, False])},
            {'enforce_stationarity': Categorical([True, False])},
            {'enforce_invertibility': Categorical([True, False])}
        ]
    
    elif model_type.lower() == 'lstm':
        return [
            # LSTM units and layers
            {'units': Integer(16, 256, 'log-uniform')},
            {'num_layers': Integer(1, 3)},
            
            # Dropout rates
            {'dropout': Real(0.0, 0.5, 'uniform')},
            {'recurrent_dropout': Real(0.0, 0.5, 'uniform')},
            
            # Training parameters
            {'learning_rate': Real(0.0001, 0.1, 'log-uniform')},
            {'batch_size': Categorical([16, 32, 64, 128])},
            {'epochs': Integer(10, 200)},
            {'optimizer': Categorical(['adam', 'rmsprop', 'sgd'])}
        ]
    
    elif model_type.lower() == 'prophet':
        return [
            # Prior scales
            {'changepoint_prior_scale': Real(0.001, 1.0, 'log-uniform')},
            {'seasonality_prior_scale': Real(0.01, 10.0, 'log-uniform')},
            {'holidays_prior_scale': Real(0.01, 10.0, 'log-uniform')},
            
            # Seasonality
            {'seasonality_mode': Categorical(['additive', 'multiplicative'])},
            {'yearly_seasonality': Categorical([True, False, 'auto'])},
            {'weekly_seasonality': Categorical([True, False, 'auto'])},
            {'daily_seasonality': Categorical([True, False, 'auto'])},
            
            # Changepoints
            {'changepoint_range': Real(0.8, 0.95, 'uniform')},
            {'n_changepoints': Integer(5, 50)}
        ]
    
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def tune_model_hyperparameters(model_type: str,
                             X: np.ndarray,
                             y: np.ndarray,
                             method: str = 'random',
                             n_iter: int = 20,
                             cv_splits: int = 5,
                             scoring: str = 'neg_mean_squared_error',
                             n_jobs: int = -1,
                             random_state: int = 42,
                             verbose: int = 1) -> Dict[str, Any]:
    """
    Convenience function for hyperparameter tuning.
    
    Args:
        model_type: Type of model ('arima', 'lstm', 'prophet').
        X: Training data.
        y: Target values.
        method: Tuning method ('grid', 'random', or 'bayesian').
        n_iter: Number of iterations for random/bayesian search.
        cv_splits: Number of cross-validation splits.
        scoring: Scoring metric to optimize.
        n_jobs: Number of jobs to run in parallel.
        random_state: Random seed for reproducibility.
        verbose: Verbosity level.
        
    Returns:
        Dictionary with tuning results.
    """
    # Create model instance
    if model_type.lower() == 'arima':
        from .arima_model import ARIMAModel
        model = ARIMAModel()
        param_grid = create_search_space('arima')
    
    elif model_type.lower() == 'lstm':
        from .lstm_model import LSTMModel
        model = LSTMModel()
        param_grid = create_search_space('lstm')
    
    elif model_type.lower() == 'prophet':
        from .prophet_model import ProphetModel
        model = ProphetModel()
        param_grid = create_search_space('prophet')
    
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # Initialize tuner
    tuner = HyperparameterTuner(
        model=model,
        param_grid=param_grid,
        cv_splits=cv_splits,
        scoring=scoring,
        n_jobs=n_jobs,
        random_state=random_state,
        verbose=verbose
    )
    
    # Perform tuning
    if method.lower() == 'grid':
        results = tuner.grid_search(X, y)
    
    elif method.lower() == 'random':
        results = tuner.random_search(X, y, n_iter=n_iter)
    
    elif method.lower() == 'bayesian':
        search_spaces = create_bayesian_search_space(model_type)
        results = tuner.bayesian_optimization(
            X, y,
            search_spaces=search_spaces,
            n_iter=n_iter,
            n_jobs=n_jobs if n_jobs == 1 else 1  # Bayesian search doesn't support n_jobs > 1
        )
    
    else:
        raise ValueError(f"Unsupported tuning method: {method}")
    
    return results
