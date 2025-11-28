import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Union
import pandas_ta as ta
from talib import abstract
import logging
from datetime import datetime, timedelta

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DataProcessor:
    """
    A class for processing and enhancing financial time series data with various technical indicators
    and data cleaning operations.
    """
    
    def __init__(self, df: Optional[pd.DataFrame] = None):
        """
        Initialize the DataProcessor with an optional DataFrame.
        
        Args:
            df: Optional pandas DataFrame with OHLCV data
        """
        self.df = df.copy() if df is not None else None
        self._validate_dataframe()
    
    def _validate_dataframe(self):
        """Validate that the DataFrame has the required OHLCV columns."""
        if self.df is None:
            return
            
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in self.df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
    
    def set_data(self, df: pd.DataFrame):
        """
        Set or update the DataFrame.
        
        Args:
            df: pandas DataFrame with OHLCV data
        """
        self.df = df.copy()
        self._validate_dataframe()
    
    def resample_data(self, interval: str) -> 'DataProcessor':
        """
        Resample the data to a different time interval.
        
        Args:
            interval: Resampling interval (e.g., '1h', '4h', '1d')
            
        Returns:
            Self for method chaining
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        # Define aggregation rules
        ohlc_dict = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }
        
        # Resample and aggregate
        self.df = self.df.resample(interval).agg(ohlc_dict).dropna()
        
        return self
    
    def add_technical_indicators(self, indicators: Optional[Dict] = None) -> 'DataProcessor':
        """
        Add technical indicators to the DataFrame.
        
        Args:
            indicators: Dictionary of indicator configurations. If None, adds default indicators.
                Example:
                {
                    'sma': [20, 50, 200],
                    'ema': [12, 26],
                    'rsi': 14,
                    'macd': {'fast': 12, 'slow': 26, 'signal': 9},
                    'bollinger': {'length': 20, 'std': 2},
                    'stoch': {'k': 14, 'd': 3, 'smooth_k': 3},
                    'adx': 14,
                    'obv': {},
                    'atr': 14,
                    'vwap': {}
                }
                
        Returns:
            Self for method chaining
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        if indicators is None:
            indicators = {
                'sma': [20, 50, 200],
                'ema': [12, 26],
                'rsi': 14,
                'macd': {'fast': 12, 'slow': 26, 'signal': 9},
                'bollinger': {'length': 20, 'std': 2},
                'stoch': {'k': 14, 'd': 3, 'smooth_k': 3},
                'adx': 14,
                'obv': {},
                'atr': 14,
                'vwap': {}
            }
        
        try:
            # Simple Moving Averages (SMA)
            if 'sma' in indicators:
                periods = indicators['sma']
                if not isinstance(periods, list):
                    periods = [periods]
                
                for period in periods:
                    self.df[f'sma_{period}'] = ta.sma(self.df['close'], length=period)
            
            # Exponential Moving Averages (EMA)
            if 'ema' in indicators:
                periods = indicators['ema']
                if not isinstance(periods, list):
                    periods = [periods]
                
                for period in periods:
                    self.df[f'ema_{period}'] = ta.ema(self.df['close'], length=period)
            
            # Relative Strength Index (RSI)
            if 'rsi' in indicators:
                period = indicators['rsi']
                self.df['rsi'] = ta.rsi(self.df['close'], length=period)
            
            # Moving Average Convergence Divergence (MACD)
            if 'macd' in indicators:
                config = indicators['macd']
                if isinstance(config, dict):
                    fast = config.get('fast', 12)
                    slow = config.get('slow', 26)
                    signal = config.get('signal', 9)
                else:
                    fast, slow, signal = 12, 26, 9
                
                macd = ta.macd(self.df['close'], fast=fast, slow=slow, signal=signal)
                self.df['macd'] = macd[f'MACD_{fast}_{slow}_{signal}']
                self.df['macd_signal'] = macd[f'MACDs_{fast}_{slow}_{signal}']
                self.df['macd_hist'] = macd[f'MACDh_{fast}_{slow}_{signal}']
            
            # Bollinger Bands
            if 'bollinger' in indicators:
                config = indicators['bollinger']
                if isinstance(config, dict):
                    length = config.get('length', 20)
                    std = config.get('std', 2)
                else:
                    length, std = 20, 2
                
                bollinger = ta.bbands(
                    self.df['close'], 
                    length=length, 
                    std=std
                )
                self.df['bb_upper'] = bollinger[f'BBU_{length}_{std}']
                self.df['bb_middle'] = bollinger[f'BBM_{length}_{std}']
                self.df['bb_lower'] = bollinger[f'BBL_{length}_{std}']
                self.df['bb_width'] = (self.df['bb_upper'] - self.df['bb_lower']) / self.df['bb_middle']
            
            # Stochastic Oscillator
            if 'stoch' in indicators:
                config = indicators['stoch']
                if isinstance(config, dict):
                    k = config.get('k', 14)
                    d = config.get('d', 3)
                    smooth_k = config.get('smooth_k', 3)
                else:
                    k, d, smooth_k = 14, 3, 3
                
                stoch = ta.stoch(
                    high=self.df['high'], 
                    low=self.df['low'], 
                    close=self.df['close'],
                    k=k,
                    d=d,
                    smooth_k=smooth_k
                )
                self.df['stoch_k'] = stoch[f'STOCHk_{k}_{d}_{smooth_k}']
                self.df['stoch_d'] = stoch[f'STOCHd_{k}_{d}_{smooth_k}']
            
            # Average Directional Index (ADX)
            if 'adx' in indicators:
                period = indicators['adx']
                adx = ta.adx(
                    high=self.df['high'], 
                    low=self.df['low'], 
                    close=self.df['close'],
                    length=period
                )
                self.df['adx'] = adx[f'ADX_{period}']
                self.df['adx_pos'] = adx[f'DMP_{period}']
                self.df['adx_neg'] = adx[f'DMN_{period}']
            
            # On-Balance Volume (OBV)
            if 'obv' in indicators:
                self.df['obv'] = ta.obv(self.df['close'], self.df['volume'])
            
            # Average True Range (ATR)
            if 'atr' in indicators:
                period = indicators['atr']
                self.df['atr'] = ta.atr(
                    high=self.df['high'], 
                    low=self.df['low'], 
                    close=self.df['close'],
                    length=period
                )
            
            # Volume Weighted Average Price (VWAP)
            if 'vwap' in indicators and 'vwap' not in self.df.columns:
                # VWAP typically requires the full day's data
                if not self.df.empty:
                    # Check if we have enough data for VWAP (at least one full day)
                    if (self.df.index[-1] - self.df.index[0]) >= pd.Timedelta(days=1):
                        # Calculate VWAP for each day
                        vwap = self.df.groupby(pd.Grouper(freq='D')).apply(
                            lambda x: (x['close'] * x['volume']).cumsum() / x['volume'].cumsum()
                        )
                        # Reindex to match original index and fill forward
                        self.df['vwap'] = vwap.droplevel(0).reindex(self.df.index, method='ffill')
            
            # Add more indicators as needed...
            
            return self
            
        except Exception as e:
            logger.error(f"Error adding technical indicators: {str(e)}")
            raise
    
    def add_time_features(self) -> 'DataProcessor':
        """
        Add time-based features to the DataFrame.
        
        Returns:
            Self for method chaining
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        try:
            # Time of day features (if intraday data)
            if not self.df.empty:
                # Hour of day (0-23)
                self.df['hour'] = self.df.index.hour
                
                # Day of week (0=Monday, 6=Sunday)
                self.df['day_of_week'] = self.df.index.dayofweek
                
                # Day of month
                self.df['day_of_month'] = self.df.index.day
                
                # Month
                self.df['month'] = self.df.index.month
                
                # Quarter
                self.df['quarter'] = self.df.index.quarter
                
                # Year
                self.df['year'] = self.df.index.year
                
                # Is weekend (1 if Saturday or Sunday, else 0)
                self.df['is_weekend'] = (self.df['day_of_week'] >= 5).astype(int)
                
                # Is month end/start
                self.df['is_month_start'] = self.df.index.is_month_start.astype(int)
                self.df['is_month_end'] = self.df.index.is_month_end.astype(int)
                
                # Is quarter end/start
                self.df['is_quarter_start'] = self.df.index.is_quarter_start.astype(int)
                self.df['is_quarter_end'] = self.df.index.is_quarter_end.astype(int)
                
                # Is year end/start
                self.df['is_year_start'] = self.df.index.is_year_start.astype(int)
                self.df['is_year_end'] = self.df.index.is_year_end.astype(int)
                
                # Days until next holiday (simplified)
                # Note: For a production system, you might want to use a proper holiday calendar
                
            return self
            
        except Exception as e:
            logger.error(f"Error adding time features: {str(e)}")
            raise
    
    def handle_missing_values(self, method: str = 'ffill') -> 'DataProcessor':
        """
        Handle missing values in the DataFrame.
        
        Args:
            method: Method to handle missing values. Options: 'ffill', 'bfill', 'linear', 'spline', 'mean', 'median', 'drop'
            
        Returns:
            Self for method chaining
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        try:
            if self.df.isnull().values.any():
                if method == 'ffill':
                    self.df.ffill(inplace=True)
                elif method == 'bfill':
                    self.df.bfill(inplace=True)
                elif method == 'linear':
                    self.df.interpolate(method='linear', inplace=True)
                elif method == 'spline':
                    self.df.interpolate(method='spline', order=3, inplace=True)
                elif method == 'mean':
                    self.df.fillna(self.df.mean(), inplace=True)
                elif method == 'median':
                    self.df.fillna(self.df.median(), inplace=True)
                elif method == 'drop':
                    self.df.dropna(inplace=True)
                else:
                    raise ValueError(f"Invalid method: {method}")
                
                logger.info(f"Handled missing values using method: {method}")
            
            return self
            
        except Exception as e:
            logger.error(f"Error handling missing values: {str(e)}")
            raise
    
    def remove_outliers(self, method: str = 'zscore', threshold: float = 3.0) -> 'DataProcessor':
        """
        Remove outliers from the DataFrame.
        
        Args:
            method: Method to detect outliers. Options: 'zscore', 'iqr'
            threshold: Threshold for outlier detection (z-score or IQR multiplier)
            
        Returns:
            Self for method chaining
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        try:
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            
            if method == 'zscore':
                # Calculate z-scores for numeric columns
                z_scores = (self.df[numeric_cols] - self.df[numeric_cols].mean()) / self.df[numeric_cols].std()
                
                # Create a mask of non-outlier rows
                mask = (z_scores.abs() < threshold).all(axis=1)
                
                # Filter the DataFrame
                self.df = self.df[mask]
                
            elif method == 'iqr':
                # Calculate IQR for each numeric column
                Q1 = self.df[numeric_cols].quantile(0.25)
                Q3 = self.df[numeric_cols].quantile(0.75)
                IQR = Q3 - Q1
                
                # Create a mask of non-outlier rows
                mask = ~((self.df[numeric_cols] < (Q1 - threshold * IQR)) | 
                        (self.df[numeric_cols] > (Q3 + threshold * IQR))).any(axis=1)
                
                # Filter the DataFrame
                self.df = self.df[mask]
                
            else:
                raise ValueError(f"Invalid method: {method}")
            
            logger.info(f"Removed outliers using {method} method. New shape: {self.df.shape}")
            return self
            
        except Exception as e:
            logger.error(f"Error removing outliers: {str(e)}")
            raise
    
    def calculate_returns(self) -> 'DataProcessor':
        """
        Calculate returns and log returns.
        
        Returns:
            Self for method chaining
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        try:
            if 'close' in self.df.columns:
                # Simple returns
                self.df['return'] = self.df['close'].pct_change()
                
                # Log returns (add small constant to avoid log(0))
                self.df['log_return'] = np.log(self.df['close'] / self.df['close'].shift(1))
                
                # Cumulative returns
                self.df['cumulative_return'] = (1 + self.df['return']).cumprod() - 1
                
                # Volatility (standard deviation of returns)
                self.df['volatility_20'] = self.df['return'].rolling(window=20).std() * np.sqrt(252)  # Annualized
                self.df['volatility_60'] = self.df['return'].rolling(window=60).std() * np.sqrt(252)  # Annualized
                
            return self
            
        except Exception as e:
            logger.error(f"Error calculating returns: {str(e)}")
            raise
    
    def add_lag_features(self, lags: List[int], columns: List[str] = None) -> 'DataProcessor':
        """
        Add lagged features to the DataFrame.
        
        Args:
            lags: List of lag periods (e.g., [1, 2, 3] for lag-1, lag-2, lag-3)
            columns: List of columns to create lags for. If None, uses all numeric columns.
            
        Returns:
            Self for method chaining
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        try:
            if columns is None:
                columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
            
            for col in columns:
                for lag in lags:
                    self.df[f'{col}_lag{lag}'] = self.df[col].shift(lag)
            
            return self
            
        except Exception as e:
            logger.error(f"Error adding lag features: {str(e)}")
            raise
    
    def add_rolling_features(self, windows: List[int], columns: List[str] = None, 
                           functions: List[str] = None) -> 'DataProcessor':
        """
        Add rolling window features to the DataFrame.
        
        Args:
            windows: List of window sizes (e.g., [5, 10, 20] for 5, 10, and 20-period windows)
            columns: List of columns to create rolling features for. If None, uses all numeric columns.
            functions: List of aggregation functions. If None, uses ['mean', 'std', 'min', 'max']
            
        Returns:
            Self for method chaining
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        if functions is None:
            functions = ['mean', 'std', 'min', 'max']
        
        try:
            if columns is None:
                columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
            
            for col in columns:
                for window in windows:
                    if 'mean' in functions:
                        self.df[f'{col}_roll_mean_{window}'] = self.df[col].rolling(window=window).mean()
                    if 'std' in functions:
                        self.df[f'{col}_roll_std_{window}'] = self.df[col].rolling(window=window).std()
                    if 'min' in functions:
                        self.df[f'{col}_roll_min_{window}'] = self.df[col].rolling(window=window).min()
                    if 'max' in functions:
                        self.df[f'{col}_roll_max_{window}'] = self.df[col].rolling(window=window).max()
                    if 'median' in functions:
                        self.df[f'{col}_roll_median_{window}'] = self.df[col].rolling(window=window).median()
                    if 'sum' in functions:
                        self.df[f'{col}_roll_sum_{window}'] = self.df[col].rolling(window=window).sum()
            
            return self
            
        except Exception as e:
            logger.error(f"Error adding rolling features: {str(e)}")
            raise
    
    def add_target_variable(self, periods_ahead: int = 1, method: str = 'return') -> 'DataProcessor':
        """
        Add a target variable for supervised learning.
        
        Args:
            periods_ahead: Number of periods ahead to predict
            method: Method to create the target. Options: 'return', 'direction', 'log_return'
            
        Returns:
            Self for method chaining
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        try:
            if 'close' in self.df.columns:
                if method == 'return':
                    self.df['target'] = self.df['close'].pct_change(periods=periods_ahead).shift(-periods_ahead)
                elif method == 'direction':
                    self.df['target'] = (self.df['close'].shift(-periods_ahead) > self.df['close']).astype(int)
                elif method == 'log_return':
                    self.df['target'] = np.log(self.df['close'].shift(-periods_ahead) / self.df['close'])
                else:
                    raise ValueError(f"Invalid method: {method}")
                
                # Remove rows with NaN target values (last 'periods_ahead' rows)
                self.df.dropna(subset=['target'], inplace=True)
            
            return self
            
        except Exception as e:
            logger.error(f"Error adding target variable: {str(e)}")
            raise
    
    def prepare_for_training(self, test_size: float = 0.2, target_col: str = 'target', 
                           drop_na: bool = True, scale: bool = False, scaler=None):
        """
        Prepare the data for training machine learning models.
        
        Args:
            test_size: Fraction of data to use for testing
            target_col: Name of the target column
            drop_na: Whether to drop rows with NaN values
            scale: Whether to scale the features
            scaler: Scaler object (if None, uses StandardScaler)
            
        Returns:
            X_train, X_test, y_train, y_test, feature_names
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        try:
            # Make a copy of the DataFrame to avoid modifying the original
            df = self.df.copy()
            
            # Drop rows with NaN values if requested
            if drop_na:
                df = df.dropna()
            
            # Separate features and target
            if target_col in df.columns:
                X = df.drop(columns=[target_col])
                y = df[target_col]
            else:
                X = df
                y = None
            
            # Convert categorical variables to dummy/one-hot encoded variables
            X = pd.get_dummies(X)
            
            # Split into train and test sets
            if y is not None and test_size > 0:
                from sklearn.model_selection import train_test_split
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, shuffle=False
                )
            else:
                X_train, X_test = X, None
                y_train, y_test = y, None
            
            # Scale the features if requested
            if scale:
                if scaler is None:
                    from sklearn.preprocessing import StandardScaler
                    scaler = StandardScaler()
                    X_train = scaler.fit_transform(X_train)
                    if X_test is not None:
                        X_test = scaler.transform(X_test)
                else:
                    X_train = scaler.fit_transform(X_train)
                    if X_test is not None:
                        X_test = scaler.transform(X_test)
            
            # Get feature names
            feature_names = X.columns.tolist()
            
            return X_train, X_test, y_train, y_test, feature_names
            
        except Exception as e:
            logger.error(f"Error preparing data for training: {str(e)}")
            raise
    
    def get_processed_data(self, drop_na: bool = True) -> pd.DataFrame:
        """
        Get the processed DataFrame.
        
        Args:
            drop_na: Whether to drop rows with NaN values
            
        Returns:
            Processed pandas DataFrame
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        df = self.df.copy()
        
        if drop_na:
            df = df.dropna()
        
        return df
    
    def save_to_csv(self, filepath: str, index: bool = True):
        """
        Save the processed DataFrame to a CSV file.
        
        Args:
            filepath: Path to save the CSV file
            index: Whether to write row names (index)
        """
        if self.df is not None:
            self.df.to_csv(filepath, index=index)
            logger.info(f"Data saved to {filepath}")
        else:
            logger.warning("No data to save")
