import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Union, Optional, Callable
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    make_scorer
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define scoring metrics
SCORING = {
    'mse': 'neg_mean_squared_error',
    'rmse': 'neg_root_mean_squared_error',
    'mae': 'neg_mean_absolute_error',
    'mape': 'neg_mean_absolute_percentage_error',
    'r2': 'r2'
}

def calculate_metrics(y_true: Union[np.ndarray, pd.Series], 
                     y_pred: Union[np.ndarray, pd.Series],
                     prefix: str = '') -> Dict[str, float]:
    """
    Calculate evaluation metrics for regression.
    
    Args:
        y_true: True target values.
        y_pred: Predicted values.
        prefix: Prefix to add to metric names.
        
    Returns:
        Dictionary of metric names and values.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    # Remove any NaN or inf values
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0 or len(y_pred) == 0:
        logger.warning("No valid data points for metric calculation.")
        return {}
    
    metrics = {
        f"{prefix}mse": mean_squared_error(y_true, y_pred),
        f"{prefix}rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        f"{prefix}mae": mean_absolute_error(y_true, y_pred),
        f"{prefix}mape": mean_absolute_percentage_error(y_true, y_pred) * 100,  # as percentage
        f"{prefix}r2": r2_score(y_true, y_pred)
    }
    
    return metrics

def time_series_cv_score(model, X: np.ndarray, y: np.ndarray, 
                        cv_splits: int = 5, 
                        test_size: Optional[int] = None,
                        gap: int = 0,
                        scoring: Union[str, Callable] = 'neg_mean_squared_error',
                        verbose: int = 0) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Perform time series cross-validation.
    
    Args:
        model: Model with scikit-learn interface (fit/predict).
        X: Feature matrix.
        y: Target values.
        cv_splits: Number of cross-validation splits.
        test_size: Size of the test set for each split. If None, uses 1/cv_splits of the data.
        gap: Number of samples to exclude from the end of each training set.
        scoring: Scoring metric (string or callable).
        verbose: Verbosity level.
        
    Returns:
        Tuple of (scores, metrics) where scores is an array of scores for each fold,
        and metrics is a dictionary of aggregated metrics.
    """
    if test_size is None:
        test_size = len(X) // (cv_splits + 1)
    
    tscv = TimeSeriesSplit(
        n_splits=cv_splits,
        test_size=test_size,
        gap=gap
    )
    
    scores = cross_val_score(
        model, X, y, 
        cv=tscv, 
        scoring=scoring,
        n_jobs=-1,
        verbose=verbose
    )
    
    # Calculate metrics
    if isinstance(scoring, str) and scoring.startswith('neg_'):
        # For negative metrics, we want to report the positive version
        scores = -scores
        
        if scoring == 'neg_mean_squared_error':
            metrics = {
                'mean_mse': np.mean(scores),
                'std_mse': np.std(scores),
                'min_mse': np.min(scores),
                'max_mse': np.max(scores)
            }
        elif scoring == 'neg_root_mean_squared_error':
            metrics = {
                'mean_rmse': np.mean(scores),
                'std_rmse': np.std(scores),
                'min_rmse': np.min(scores),
                'max_rmse': np.max(scores)
            }
        elif scoring == 'neg_mean_absolute_error':
            metrics = {
                'mean_mae': np.mean(scores),
                'std_mae': np.std(scores),
                'min_mae': np.min(scores),
                'max_mae': np.max(scores)
            }
        elif scoring == 'neg_mean_absolute_percentage_error':
            metrics = {
                'mean_mape': np.mean(scores) * 100,  # as percentage
                'std_mape': np.std(scores) * 100,
                'min_mape': np.min(scores) * 100,
                'max_mape': np.max(scores) * 100
            }
        else:
            metrics = {
                'mean_score': np.mean(scores),
                'std_score': np.std(scores),
                'min_score': np.min(scores),
                'max_score': np.max(scores)
            }
    else:
        metrics = {
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'min_score': np.min(scores),
            'max_score': np.max(scores)
        }
    
    return scores, metrics

def evaluate_model(model, 
                  X_train: np.ndarray, 
                  y_train: np.ndarray, 
                  X_test: Optional[np.ndarray] = None, 
                  y_test: Optional[np.ndarray] = None,
                  cv_splits: int = 5,
                  scoring: str = 'neg_mean_squared_error',
                  return_scores: bool = False) -> Dict[str, Union[float, np.ndarray]]:
    """
    Evaluate a model using cross-validation and optionally on a test set.
    
    Args:
        model: Model to evaluate.
        X_train: Training features.
        y_train: Training target values.
        X_test: Test features. If None, only cross-validation is performed.
        y_test: Test target values. Required if X_test is provided.
        cv_splits: Number of cross-validation splits.
        scoring: Scoring metric.
        return_scores: Whether to return the raw CV scores.
        
    Returns:
        Dictionary of evaluation results.
    """
    results = {}
    
    # Perform cross-validation
    cv_scores, cv_metrics = time_series_cv_score(
        model, X_train, y_train, 
        cv_splits=cv_splits,
        scoring=scoring
    )
    
    results['cv_scores'] = cv_scores
    results.update(cv_metrics)
    
    # Fit the model on the full training data
    model.fit(X_train, y_train)
    
    # Make predictions on training data
    y_train_pred = model.predict(X_train)
    train_metrics = calculate_metrics(y_train, y_train_pred, 'train_')
    results.update(train_metrics)
    
    # Evaluate on test data if provided
    if X_test is not None and y_test is not None:
        y_test_pred = model.predict(X_test)
        test_metrics = calculate_metrics(y_test, y_test_pred, 'test_')
        results.update(test_metrics)
    
    if not return_scores:
        results.pop('cv_scores', None)
    
    return results

def compare_models(models: Dict[str, object],
                  X: np.ndarray,
                  y: np.ndarray,
                  cv_splits: int = 5,
                  scoring: str = 'neg_mean_squared_error',
                  sort_by: str = 'test_rmse') -> pd.DataFrame:
    """
    Compare multiple models using cross-validation.
    
    Args:
        models: Dictionary of model names and model instances.
        X: Feature matrix.
        y: Target values.
        cv_splits: Number of cross-validation splits.
        scoring: Scoring metric.
        sort_by: Metric to sort results by.
        
    Returns:
        DataFrame with model comparison results.
    """
    results = []
    
    for name, model in models.items():
        logger.info(f"Evaluating model: {name}")
        
        try:
            # Split data into train and test sets
            train_size = int(len(X) * 0.8)  # 80% for training
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            # Evaluate model
            metrics = evaluate_model(
                model, X_train, y_train, X_test, y_test,
                cv_splits=cv_splits,
                scoring=scoring
            )
            
            # Add model name to metrics
            metrics['model'] = name
            results.append(metrics)
            
        except Exception as e:
            logger.error(f"Error evaluating model {name}: {str(e)}")
            continue
    
    # Convert to DataFrame
    if not results:
        return pd.DataFrame()
    
    df_results = pd.DataFrame(results)
    
    # Set model as index
    df_results = df_results.set_index('model')
    
    # Sort by the specified metric
    if sort_by in df_results.columns:
        df_results = df_results.sort_values(by=sort_by)
    
    return df_results

def plot_model_comparison(results: pd.DataFrame, 
                         metric: str = 'test_rmse',
                         title: str = 'Model Comparison',
                         figsize: Tuple[int, int] = (12, 6)) -> plt.Figure:
    """
    Plot model comparison results.
    
    Args:
        results: DataFrame with model comparison results.
        metric: Metric to plot.
        title: Plot title.
        figsize: Figure size.
        
    Returns:
        Matplotlib Figure object.
    """
    if metric not in results.columns:
        raise ValueError(f"Metric '{metric}' not found in results.")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Sort by the metric
    results_sorted = results.sort_values(by=metric, ascending=False)
    
    # Create bar plot
    ax.barh(results_sorted.index, results_sorted[metric])
    
    # Add value labels
    for i, v in enumerate(results_sorted[metric]):
        ax.text(v + 0.01 * v, i, f"{v:.4f}", va='center')
    
    # Customize plot
    ax.set_xlabel(metric)
    ax.set_title(title)
    plt.tight_layout()
    
    return fig

def plot_prediction(y_true: Union[np.ndarray, pd.Series],
                   y_pred: Union[np.ndarray, pd.Series],
                   title: str = 'Actual vs Predicted',
                   figsize: Tuple[int, int] = (12, 6)) -> plt.Figure:
    """
    Plot actual vs predicted values.
    
    Args:
        y_true: True target values.
        y_pred: Predicted values.
        title: Plot title.
        figsize: Figure size.
        
    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Convert to numpy arrays if they're pandas objects
    y_true = y_true.values if hasattr(y_true, 'values') else y_true
    y_pred = y_pred.values if hasattr(y_pred, 'values') else y_pred
    
    # Plot actual vs predicted
    ax.plot(y_true, label='Actual', color='blue', alpha=0.7)
    ax.plot(y_pred, label='Predicted', color='red', alpha=0.7, linestyle='--')
    
    # Add error shading
    error = y_true - y_pred
    ax.fill_between(
        range(len(y_true)),
        y_pred - error,
        y_pred + error,
        color='gray',
        alpha=0.2,
        label='Error'
    )
    
    # Customize plot
    ax.set_title(title)
    ax.set_xlabel('Time')
    ax.set_ylabel('Value')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    return fig

def plot_residuals(y_true: Union[np.ndarray, pd.Series],
                  y_pred: Union[np.ndarray, pd.Series],
                  title: str = 'Residuals Plot',
                  figsize: Tuple[int, int] = (12, 6)) -> plt.Figure:
    """
    Plot residuals vs predicted values.
    
    Args:
        y_true: True target values.
        y_pred: Predicted values.
        title: Plot title.
        figsize: Figure size.
        
    Returns:
        Matplotlib Figure object.
    """
    # Convert to numpy arrays if they're pandas objects
    y_true = y_true.values if hasattr(y_true, 'values') else y_true
    y_pred = y_pred.values if hasattr(y_pred, 'values') else y_pred
    
    # Calculate residuals
    residuals = y_true - y_pred
    
    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Residuals vs Predicted
    ax1.scatter(y_pred, residuals, alpha=0.5)
    ax1.axhline(y=0, color='r', linestyle='--')
    ax1.set_xlabel('Predicted Values')
    ax1.set_ylabel('Residuals')
    ax1.set_title('Residuals vs Predicted')
    
    # Histogram of residuals
    sns.histplot(residuals, kde=True, ax=ax2)
    ax2.axvline(x=0, color='r', linestyle='--')
    ax2.set_xlabel('Residuals')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of Residuals')
    
    plt.suptitle(title)
    plt.tight_layout()
    
    return fig

def calculate_feature_importance(model, 
                               feature_names: List[str],
                               X_test: np.ndarray,
                               y_test: np.ndarray,
                               n_repeats: int = 10,
                               random_state: int = 42) -> pd.DataFrame:
    """
    Calculate permutation feature importance.
    
    Args:
        model: Fitted model with predict method.
        feature_names: List of feature names.
        X_test: Test features.
        y_test: Test target values.
        n_repeats: Number of permutations.
        random_state: Random seed for reproducibility.
        
    Returns:
        DataFrame with feature importances.
    """
    from sklearn.inspection import permutation_importance
    
    # Calculate permutation importance
    result = permutation_importance(
        model, X_test, y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1
    )
    
    # Create DataFrame with results
    importances = pd.DataFrame(
        data={
            'feature': feature_names,
            'importance_mean': result.importances_mean,
            'importance_std': result.importances_std
        }
    )
    
    # Sort by importance
    importances = importances.sort_values('importance_mean', ascending=False)
    
    return importances

def plot_feature_importance(importances: pd.DataFrame,
                          title: str = 'Feature Importance',
                          figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
    """
    Plot feature importances.
    
    Args:
        importances: DataFrame with feature importances.
        title: Plot title.
        figsize: Figure size.
        
    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create bar plot
    ax.barh(importances['feature'], 
            importances['importance_mean'],
            xerr=importances['importance_std'],
            capsize=5)
    
    # Customize plot
    ax.set_xlabel('Importance')
    ax.set_title(title)
    plt.gca().invert_yaxis()  # Most important on top
    plt.tight_layout()
    
    return fig
