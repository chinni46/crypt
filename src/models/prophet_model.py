import warnings
from typing import Dict, List, Optional, Tuple, Union, Any
import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from prophet.plot import plot_cross_validation_metric
import matplotlib.pyplot as plt

from .base_model import BaseModel

# Suppress Stan fit warnings
warnings.filterwarnings('ignore', module='prophet')

class ProphetModel(BaseModel):
    """
    Facebook's Prophet model for time series forecasting.
    
    This class provides a scikit-learn compatible interface for Prophet,
    which is designed for forecasting time series data with daily observations
    that display patterns on different time scales.
    """
    
    def __init__(self,
                 growth: str = 'linear',
                 changepoints: Optional[List[str]] = None,
                 n_changepoints: int = 25,
                 changepoint_range: float = 0.8,
                 yearly_seasonality: Union[bool, int] = 'auto',
                 weekly_seasonality: Union[bool, int] = 'auto',
                 daily_seasonality: Union[bool, int] = 'auto',
                 holidays: Optional[pd.DataFrame] = None,
                 seasonality_mode: str = 'additive',
                 seasonality_prior_scale: float = 10.0,
                 holidays_prior_scale: float = 10.0,
                 changepoint_prior_scale: float = 0.05,
                 mcmc_samples: int = 0,
                 interval_width: float = 0.8,
                 uncertainty_samples: int = 1000,
                 stan_backend: Optional[str] = None,
                 **kwargs):
        """
        Initialize the Prophet model.
        
        Args:
            growth: Type of growth trend. Options: 'linear', 'logistic', 'flat'.
            changepoints: List of dates at which to include potential changepoints.
            n_changepoints: Number of potential changepoints to include.
            changepoint_range: Proportion of history in which trend changepoints will be estimated.
            yearly_seasonality: Fit yearly seasonality. Can be 'auto', True, False, or a number of Fourier terms.
            weekly_seasonality: Fit weekly seasonality. Can be 'auto', True, False, or a number of Fourier terms.
            daily_seasonality: Fit daily seasonality. Can be 'auto', True, False, or a number of Fourier terms.
            holidays: DataFrame with columns 'holiday' (string) and 'ds' (date type).
            seasonality_mode: 'additive' or 'multiplicative'.
            seasonality_prior_scale: Parameter modulating the strength of the seasonality model.
            holidays_prior_scale: Parameter modulating the strength of the holiday components.
            changepoint_prior_scale: Parameter modulating the flexibility of the automatic changepoint selection.
            mcmc_samples: If > 0, uses MCMC to sample from the posterior distribution.
            interval_width: Width of the uncertainty intervals.
            uncertainty_samples: Number of simulated draws used to estimate uncertainty intervals.
            stan_backend: Custom stan model backend to use.
            **kwargs: Additional arguments passed to the Prophet constructor.
        """
        super().__init__(name="Prophet")
        
        # Store parameters
        self.growth = growth
        self.changepoints = changepoints
        self.n_changepoints = n_changepoints
        self.changepoint_range = changepoint_range
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.holidays = holidays
        self.seasonality_mode = seasonality_mode
        self.seasonality_prior_scale = seasonality_prior_scale
        self.holidays_prior_scale = holidays_prior_scale
        self.changepoint_prior_scale = changepoint_prior_scale
        self.mcmc_samples = mcmc_samples
        self.interval_width = interval_width
        self.uncertainty_samples = uncertainty_samples
        self.stan_backend = stan_backend
        self.kwargs = kwargs
        
        # Initialize model
        self.model = None
        self.fitted_model = None
        self._fitted = False
        
        # Store parameters for get_params
        self.params = {
            'growth': growth,
            'changepoints': changepoints,
            'n_changepoints': n_changepoints,
            'changepoint_range': changepoint_range,
            'yearly_seasonality': yearly_seasonality,
            'weekly_seasonality': weekly_seasonality,
            'daily_seasonality': daily_seasonality,
            'seasonality_mode': seasonality_mode,
            'seasonality_prior_scale': seasonality_prior_scale,
            'holidays_prior_scale': holidays_prior_scale,
            'changepoint_prior_scale': changepoint_prior_scale,
            'mcmc_samples': mcmc_samples,
            'interval_width': interval_width,
            'uncertainty_samples': uncertainty_samples,
            'stan_backend': stan_backend,
            **kwargs
        }
    
    def fit(self, 
            X: Union[pd.Series, pd.DataFrame], 
            y: Optional[Union[pd.Series, np.ndarray]] = None, 
            **kwargs) -> 'ProphetModel':
        """
        Fit the Prophet model to the time series data.
        
        Args:
            X: Time index (DatetimeIndex) or a DataFrame with a 'ds' column.
            y: Time series values. If None, X should be a DataFrame with 'y' column.
            **kwargs: Additional arguments to pass to the fit method.
            
        Returns:
            Self for method chaining.
        """
        # Prepare the data in Prophet format
        if y is not None:
            # X is the time index, y is the time series values
            if hasattr(X, 'index') and hasattr(X.index, 'to_series'):
                df = pd.DataFrame({
                    'ds': X.index.to_series(),
                    'y': y.values if hasattr(y, 'values') else y
                })
            else:
                # If X is not a pandas object with datetime index, assume it's a list/array of dates
                df = pd.DataFrame({
                    'ds': pd.to_datetime(X),
                    'y': y.values if hasattr(y, 'values') else y
                })
        else:
            # X should be a DataFrame with 'ds' and 'y' columns
            if isinstance(X, pd.DataFrame):
                df = X.copy()
                if 'ds' not in df.columns or 'y' not in df.columns:
                    raise ValueError("When X is a DataFrame, it must contain 'ds' and 'y' columns.")
            else:
                raise ValueError("When y is None, X must be a DataFrame with 'ds' and 'y' columns.")
        
        # Initialize the model
        self.model = Prophet(
            growth=self.growth,
            changepoints=self.changepoints,
            n_changepoints=self.n_changepoints,
            changepoint_range=self.changepoint_range,
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            holidays=self.holidays,
            seasonality_mode=self.seasonality_mode,
            seasonality_prior_scale=self.seasonality_prior_scale,
            holidays_prior_scale=self.holidays_prior_scale,
            changepoint_prior_scale=self.changepoint_prior_scale,
            mcmc_samples=self.mcmc_samples,
            interval_width=self.interval_width,
            uncertainty_samples=self.uncertainty_samples,
            stan_backend=self.stan_backend,
            **self.kwargs
        )
        
        # Fit the model
        self.fitted_model = self.model.fit(df, **kwargs)
        self._fitted = True
        self.is_trained = True
        
        # Store the training data for later use
        self.train_df = df
        
        # Calculate training metrics
        y_true = df['y'].values
        y_pred = self.predict(df['ds'])
        
        self.evaluate(y_true, y_pred, 'train')
        
        return self
    
    def predict(self, 
                X: Union[pd.Series, pd.DataFrame, int], 
                **kwargs) -> np.ndarray:
        """
        Make predictions using the fitted Prophet model.
        
        Args:
            X: Dates to predict for. Can be:
               - A pandas Series or DatetimeIndex
               - A DataFrame with a 'ds' column
               - An integer number of periods to forecast into the future
            **kwargs: Additional arguments to pass to the predict method.
            
        Returns:
            Array of predicted values.
        """
        if not self._fitted or self.fitted_model is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        
        # Prepare the future dataframe
        if isinstance(X, (int, np.integer)):
            # X is the number of periods to forecast
            future = self.fitted_model.make_future_dataframe(
                periods=X,
                include_history=False,
                **kwargs
            )
        elif hasattr(X, 'index') and hasattr(X.index, 'to_series'):
            # X is a pandas Series/DataFrame with DatetimeIndex
            future = pd.DataFrame({'ds': X.index.to_series()})
        elif isinstance(X, pd.DataFrame) and 'ds' in X.columns:
            # X is already a DataFrame with 'ds' column
            future = X[['ds']].copy()
        else:
            # Assume X is a list/array of dates
            future = pd.DataFrame({'ds': pd.to_datetime(X)})
        
        # Make predictions
        forecast = self.fitted_model.predict(future, **kwargs)
        
        # Return the predicted values
        return forecast['yhat'].values
    
    def cross_validate(self,
                      horizon: str = '30 days',
                      period: Optional[str] = None,
                      initial: str = '365 days',
                      parallel: str = 'processes',
                      disable_tqdm: bool = False,
                      **kwargs) -> pd.DataFrame:
        """
        Perform cross-validation on the time series.
        
        Args:
            horizon: String with pd.Timedelta compatible style, e.g., '5 days', '3 hours', '10 seconds'.
            period: Not used, kept for compatibility.
            initial: String with pd.Timedelta compatible style. Simulated forecast will be done at this interval.
            parallel: How to parallelize the cross-validation. Options: 'processes', 'threads', or 'dask'.
            disable_tqdm: If True, disable the progress bar.
            **kwargs: Additional arguments passed to the cross_validation function.
            
        Returns:
            DataFrame with the forecast, actual values, and cutoff dates.
        """
        if not self._fitted or self.fitted_model is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        
        return cross_validation(
            model=self.fitted_model,
            horizon=horizon,
            period=period,
            initial=initial,
            parallel=parallel,
            disable_tqdm=disable_tqdm,
            **kwargs
        )
    
    def performance_metrics(self, df_cv: Optional[pd.DataFrame] = None, **kwargs) -> pd.DataFrame:
        """
        Compute performance metrics from cross-validation results.
        
        Args:
            df_cv: Cross-validation results DataFrame. If None, will run cross_validation().
            **kwargs: Additional arguments passed to the performance_metrics function.
            
        Returns:
            DataFrame with the performance metrics.
        """
        if df_cv is None:
            df_cv = self.cross_validate(**kwargs)
        
        return performance_metrics(df_cv, **kwargs)
    
    def plot_components(self, forecast: Optional[pd.DataFrame] = None, **kwargs) -> plt.Figure:
        """
        Plot the components of the model.
        
        Args:
            forecast: Forecast DataFrame from predict(). If None, will predict on training data.
            **kwargs: Additional arguments passed to the plot_components method.
            
        Returns:
            Matplotlib Figure object.
        """
        if not self._fitted or self.fitted_model is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        
        if forecast is None:
            forecast = self.fitted_model.predict()
        
        return self.fitted_model.plot_components(forecast, **kwargs)
    
    def plot_forecast(self, forecast: Optional[pd.DataFrame] = None, **kwargs) -> plt.Figure:
        """
        Plot the forecast.
        
        Args:
            forecast: Forecast DataFrame from predict(). If None, will predict on training data.
            **kwargs: Additional arguments passed to the plot method.
            
        Returns:
            Matplotlib Figure object.
        """
        if not self._fitted or self.fitted_model is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        
        if forecast is None:
            forecast = self.fitted_model.predict()
        
        return self.fitted_model.plot(forecast, **kwargs)
    
    def plot_cross_validation_metric(self,
                                   df_cv: Optional[pd.DataFrame] = None,
                                   metric: str = 'mse',
                                   **kwargs) -> plt.Figure:
        """
        Plot a cross-validation metric.
        
        Args:
            df_cv: Cross-validation results DataFrame. If None, will run cross_validate().
            metric: Metric to plot. Options: 'mse', 'rmse', 'mae', 'mape', 'mdape', 'coverage'.
            **kwargs: Additional arguments passed to plot_cross_validation_metric.
            
        Returns:
            Matplotlib Figure object.
        """
        if df_cv is None:
            df_cv = self.cross_validate(**kwargs)
        
        return plot_cross_validation_metric(df_cv, metric=metric)
    
    def add_seasonality(self, **kwargs) -> 'ProphetModel':
        """
        Add a custom seasonal component with specified period, Fourier order, and other parameters.
        
        Args:
            **kwargs: Arguments to pass to add_seasonality method.
            
        Returns:
            Self for method chaining.
        """
        if not hasattr(self, 'model') or self.model is None:
            self.model = Prophet(**self.params)
        
        self.model.add_seasonality(**kwargs)
        return self
    
    def add_country_holidays(self, country_name: str) -> 'ProphetModel':
        """
        Add country holidays to the model.
        
        Args:
            country_name: Country name to add holidays for.
            
        Returns:
            Self for method chaining.
        """
        if not hasattr(self, 'model') or self.model is None:
            self.model = Prophet(**self.params)
        
        self.model.add_country_holidays(country_name=country_name)
        return self
    
    def save(self, filepath: str):
        """
        Save the model to disk.
        
        Args:
            filepath: Path to save the model to.
        """
        import json
        import joblib
        
        if not self._fitted or self.fitted_model is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        
        # Create directory if it doesn't exist
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the model
        model_path = filepath if filepath.endswith('.json') else f"{filepath}.json"
        
        # Save the model parameters and state
        model_data = {
            'params': self.params,
            'train_metrics': self.train_metrics,
            'test_metrics': self.test_metrics,
            'model_json': self.fitted_model.to_json()
        }
        
        # Save to file
        with open(model_path, 'w') as f:
            json.dump(model_data, f)
        
        logger.info(f"Model saved to {model_path}")
    
    @classmethod
    def load(cls, filepath: str) -> 'ProphetModel':
        """
        Load a model from disk.
        
        Args:
            filepath: Path to load the model from.
            
        Returns:
            Loaded model instance.
        """
        import json
        
        model_path = filepath if filepath.endswith('.json') else f"{filepath}.json"
        
        # Load the model data
        with open(model_path, 'r') as f:
            model_data = json.load(f)
        
        # Create a new instance with the saved parameters
        instance = cls(**model_data['params'])
        
        # Restore the model state
        from prophet.serialize import model_from_json
        instance.model = model_from_json(model_data['model_json'])
        instance.fitted_model = instance.model
        instance._fitted = True
        instance.is_trained = True
        
        # Restore metrics
        instance.train_metrics = model_data.get('train_metrics', {})
        instance.test_metrics = model_data.get('test_metrics', {})
        
        logger.info(f"Model loaded from {model_path}")
        return instance
    
    def __str__(self) -> str:
        """
        String representation of the model.
        """
        return (
            f"Prophet(growth='{self.growth}', "
            f"changepoint_prior_scale={self.changepoint_prior_scale}, "
            f"seasonality_mode='{self.seasonality_mode}')"
        )
