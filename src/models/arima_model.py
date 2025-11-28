import warnings
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, Union, Tuple

from statsmodels.tsa.arima.model import ARIMA as StatsmodelsARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima
from sklearn.base import RegressorMixin

from .base_model import BaseModel

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module='statsmodels')

class ARIMAModel(BaseModel, RegressorMixin):
    """
    ARIMA (AutoRegressive Integrated Moving Average) model for time series forecasting.
    
    This class provides a scikit-learn compatible interface for ARIMA models,
    with automatic parameter selection using pmdarima's auto_arima.
    """
    
    def __init__(self, 
                 order: Optional[Tuple[int, int, int]] = None,
                 seasonal_order: Optional[Tuple[int, int, int, int]] = None,
                 auto: bool = True,
                 auto_kwargs: Optional[Dict[str, Any]] = None,
                 **kwargs):
        """
        Initialize the ARIMA model.
        
        Args:
            order: The (p,d,q) order of the model for the AR, I, and MA components.
                  If None and auto=True, will be determined automatically.
            seasonal_order: The (P,D,Q,s) order of the seasonal component.
                          If None and auto=True, will be determined automatically.
            auto: Whether to automatically determine the best ARIMA parameters.
            auto_kwargs: Additional arguments to pass to pmdarima's auto_arima.
            **kwargs: Additional arguments to pass to the underlying ARIMA model.
        """
        super().__init__(name="ARIMA")
        
        self.order = order
        self.seasonal_order = seasonal_order
        self.auto = auto
        self.auto_kwargs = auto_kwargs or {}
        self.kwargs = kwargs
        
        # Set default auto_arima parameters if not provided
        self.auto_kwargs.setdefault('suppress_warnings', True)
        self.auto_kwargs.setdefault('error_action', 'ignore')
        self.auto_kwargs.setdefault('stepwise', True)
        
        # Initialize model attributes
        self.model_ = None
        self.auto_model_ = None
        self.fitted_model_ = None
        self.X_ = None
        self.y_ = None
        
        # Set parameters
        self.params = {
            'order': order,
            'seasonal_order': seasonal_order,
            'auto': auto,
            'auto_kwargs': self.auto_kwargs,
            **kwargs
        }
    
    def fit(self, 
            X: Union[pd.Series, pd.DataFrame, np.ndarray], 
            y: Optional[Union[pd.Series, np.ndarray]] = None, 
            **kwargs) -> 'ARIMAModel':
        """
        Fit the ARIMA model to the time series data.
        
        Args:
            X: Time series data. If y is None, this should be a 1D array or Series.
               If y is provided, X should be a 2D array or DataFrame of exogenous variables.
            y: Target values. If None, X is assumed to be the time series to forecast.
            **kwargs: Additional arguments to pass to the underlying ARIMA model.
            
        Returns:
            Self for method chaining.
        """
        # Handle input data
        if y is None:
            # X is the time series
            y_series = pd.Series(X) if not isinstance(X, pd.Series) else X
            X_exog = None
        else:
            # X contains exogenous variables, y is the time series
            y_series = pd.Series(y) if not isinstance(y, pd.Series) else y
            X_exog = pd.DataFrame(X) if not isinstance(X, (pd.DataFrame, type(None))) else X
        
        # Store the data
        self.X_ = X_exog
        self.y_ = y_series
        
        # Determine order automatically if needed
        if self.auto:
            self._auto_fit(y_series, X_exog, **kwargs)
        else:
            self._manual_fit(y_series, X_exog, **kwargs)
        
        self.is_trained = True
        
        # Calculate training metrics
        if hasattr(self.fitted_model_, 'fittedvalues'):
            y_pred = self.fitted_model_.fittedvalues
            if hasattr(y_pred, 'values'):
                y_pred = y_pred.values
            
            # Align y_true with y_pred (in case of differencing)
            y_true = y_series.iloc[-len(y_pred):].values if hasattr(y_series, 'iloc') else y_series[-len(y_pred):]
            
            self.evaluate(y_true, y_pred, 'train')
        
        return self
    
    def _auto_fit(self, y: pd.Series, X: Optional[pd.DataFrame] = None, **kwargs):
        """
        Automatically determine the best ARIMA parameters and fit the model.
        """
        # Merge kwargs with auto_kwargs (auto_kwargs takes precedence)
        auto_kwargs = {**kwargs, **self.auto_kwargs}
        
        try:
            # Run auto_arima to find the best parameters
            self.auto_model_ = auto_arima(
                y,
                X=X,
                start_p=1, 
                start_q=1,
                max_p=5, 
                max_q=5,
                d=None,  # let model determine 'd'
                seasonal=True,
                m=7,  # weekly seasonality
                start_P=0,
                D=None,  # let model determine 'D'
                trace=False,
                error_action='ignore',
                suppress_warnings=True,
                stepwise=True,
                **auto_kwargs
            )
            
            # Get the best parameters
            self.order = self.auto_model_.order
            self.seasonal_order = self.auto_model_.seasonal_order
            
            # Fit the model with the best parameters
            self._fit_model(y, X, **kwargs)
            
        except Exception as e:
            # Fall back to manual fitting if auto_arima fails
            print(f"Auto ARIMA failed: {str(e)}. Falling back to manual ARIMA.")
            self.auto = False
            self.order = self.order or (1, 1, 1)
            self.seasonal_order = self.seasonal_order or (0, 0, 0, 0)
            self._manual_fit(y, X, **kwargs)
    
    def _manual_fit(self, y: pd.Series, X: Optional[pd.DataFrame] = None, **kwargs):
        """
        Fit the ARIMA model with manually specified parameters.
        """
        # Set default order if not provided
        if self.order is None:
            self.order = (1, 1, 1)
        
        # Set default seasonal_order if not provided
        if self.seasonal_order is None:
            self.seasonal_order = (0, 0, 0, 0)
        
        # Fit the model
        self._fit_model(y, X, **kwargs)
    
    def _fit_model(self, y: pd.Series, X: Optional[pd.DataFrame] = None, **kwargs):
        """
        Internal method to fit the ARIMA/SARIMAX model.
        """
        # Merge instance kwargs with method kwargs (method kwargs take precedence)
        model_kwargs = {**self.kwargs, **kwargs}
        
        # Check if we have a seasonal component
        has_seasonality = any(x > 0 for x in self.seasonal_order[:3])
        
        try:
            if has_seasonality or X is not None:
                # Use SARIMAX for seasonal models or models with exogenous variables
                self.model_ = SARIMAX(
                    endog=y,
                    exog=X,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    **model_kwargs
                )
            else:
                # Use ARIMA for non-seasonal models without exogenous variables
                self.model_ = StatsmodelsARIMA(
                    endog=y,
                    order=self.order,
                    **model_kwargs
                )
            
            # Fit the model
            self.fitted_model_ = self.model_.fit(disp=0)
            
        except Exception as e:
            # If fitting fails, try with a simpler model
            print(f"Model fitting failed with error: {str(e)}. Trying a simpler model...")
            
            # Try with a simpler model (no seasonality, basic order)
            self.order = (1, 1, 1)
            self.seasonal_order = (0, 0, 0, 0)
            
            if X is not None:
                self.model_ = SARIMAX(
                    endog=y,
                    exog=X,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    **model_kwargs
                )
            else:
                self.model_ = StatsmodelsARIMA(
                    endog=y,
                    order=self.order,
                    **model_kwargs
                )
            
            self.fitted_model_ = self.model_.fit(disp=0)
    
    def predict(self, 
                X: Optional[Union[pd.Series, pd.DataFrame, np.ndarray, int]] = None, 
                steps: Optional[int] = None,
                **kwargs) -> np.ndarray:
        """
        Make predictions using the fitted ARIMA model.
        
        Args:
            X: Exogenous variables for prediction. If an integer, it's interpreted as the number of steps to forecast.
            steps: Number of time steps to forecast. If X is provided and is not an integer, this is ignored.
            **kwargs: Additional arguments to pass to the predict method.
            
        Returns:
            Array of predicted values.
        """
        if not self.is_trained or self.fitted_model_ is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        
        # Handle different input types for X
        if X is None and steps is None:
            # Default to one-step ahead forecast
            steps = 1
            X_exog = None
        elif isinstance(X, int):
            # X is the number of steps to forecast
            steps = X
            X_exog = None
        else:
            # X contains exogenous variables
            X_exog = pd.DataFrame(X) if not isinstance(X, (pd.DataFrame, type(None))) else X
            steps = len(X_exog) if steps is None else steps
        
        try:
            # Make predictions
            if hasattr(self.fitted_model_, 'get_forecast'):
                # For SARIMAX models
                forecast = self.fitted_model_.get_forecast(steps=steps, exog=X_exog, **kwargs)
                preds = forecast.predicted_mean
            else:
                # For ARIMA models
                preds = self.fitted_model_.forecast(steps=steps, exog=X_exog, **kwargs)
            
            # Convert to numpy array if needed
            if hasattr(preds, 'values'):
                return preds.values
            return np.array(preds)
            
        except Exception as e:
            print(f"Prediction failed: {str(e)}. Returning NaN predictions.")
            return np.full(steps, np.nan)
    
    def get_summary(self) -> str:
        """
        Get a summary of the fitted model.
        
        Returns:
            Model summary as a string.
        """
        if self.fitted_model_ is not None:
            return str(self.fitted_model_.summary())
        return "Model has not been fitted yet."
    
    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """
        Get parameters for this estimator.
        
        Args:
            deep: If True, will return the parameters for this estimator and contained subobjects.
            
        Returns:
            Parameter names mapped to their values.
        """
        params = super().get_params()
        params.update({
            'order': self.order,
            'seasonal_order': self.seasonal_order,
            'auto': self.auto,
            'auto_kwargs': self.auto_kwargs,
            **self.kwargs
        })
        return params
    
    def set_params(self, **params) -> 'ARIMAModel':
        """
        Set the parameters of this estimator.
        
        Args:
            **params: Estimator parameters.
            
        Returns:
            Self for method chaining.
        """
        # Handle auto_kwargs separately
        auto_kwargs = params.pop('auto_kwargs', None)
        if auto_kwargs is not None:
            self.auto_kwargs.update(auto_kwargs)
        
        # Update other parameters
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                self.kwargs[key] = value
        
        # Update params dict
        self.params.update(self.get_params())
        
        return self
    
    def __str__(self) -> str:
        """
        String representation of the model.
        """
        if self.auto and self.auto_model_ is not None:
            return f"ARIMA(order={self.order}, seasonal_order={self.seasonal_order}, AIC={self.auto_model_.aic:.2f})"
        return f"ARIMA(order={self.order}, seasonal_order={self.seasonal_order})"
