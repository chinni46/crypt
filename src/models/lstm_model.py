import os
import warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0=INFO, 1=WARNING, 2=ERROR, 3=FATAL
import tensorflow as tf
from tensorflow.keras.models import Sequential, save_model, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error

from .base_model import BaseModel

# Suppress warnings
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

class LSTMModel(BaseModel):
    """
    LSTM (Long Short-Term Memory) model for time series forecasting.
    
    This class implements a flexible LSTM model for both univariate and multivariate
    time series forecasting, with support for bidirectional layers, dropout, and
    various other hyperparameters.
    """
    
    def __init__(self,
                 sequence_length: int = 30,
                 units: List[int] = [50, 50],
                 dropout: float = 0.2,
                 recurrent_dropout: float = 0.2,
                 bidirectional: bool = False,
                 epochs: int = 100,
                 batch_size: int = 32,
                 learning_rate: float = 0.001,
                 validation_split: float = 0.1,
                 early_stopping_patience: int = 10,
                 reduce_lr_patience: int = 5,
                 use_batch_norm: bool = False,
                 use_attention: bool = False,
                 l2_reg: float = 0.0,
                 scaler_type: str = 'minmax',
                 **kwargs):
        """
        Initialize the LSTM model.
        
        Args:
            sequence_length: Number of time steps to look back for each prediction.
            units: List of integers, where each element represents the number of
                  units in each LSTM layer.
            dropout: Dropout rate for the LSTM layers.
            recurrent_dropout: Recurrent dropout rate for the LSTM layers.
            bidirectional: Whether to use bidirectional LSTM layers.
            epochs: Maximum number of training epochs.
            batch_size: Number of samples per gradient update.
            learning_rate: Learning rate for the optimizer.
            validation_split: Fraction of the training data to use for validation.
            early_stopping_patience: Number of epochs with no improvement after which training will be stopped.
            reduce_lr_patience: Number of epochs with no improvement after which learning rate will be reduced.
            use_batch_norm: Whether to use batch normalization between LSTM layers.
            use_attention: Whether to use attention mechanism (not implemented yet).
            l2_reg: L2 regularization factor.
            scaler_type: Type of scaler to use ('minmax' or 'standard').
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name="LSTM")
        
        # Model architecture parameters
        self.sequence_length = sequence_length
        self.units = units
        self.dropout = dropout
        self.recurrent_dropout = recurrent_dropout
        self.bidirectional = bidirectional
        self.use_batch_norm = use_batch_norm
        self.use_attention = use_attention
        self.l2_reg = l2_reg
        
        # Training parameters
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.validation_split = validation_split
        self.early_stopping_patience = early_stopping_patience
        self.reduce_lr_patience = reduce_lr_patience
        
        # Data preprocessing
        self.scaler_type = scaler_type
        self.scaler = None
        self.feature_scaler = None
        self.target_scaler = None
        
        # Model components
        self.model = None
        self.history = None
        self.n_features = None
        self.n_targets = None
        
        # Store parameters
        self.params = {
            'sequence_length': sequence_length,
            'units': units,
            'dropout': dropout,
            'recurrent_dropout': recurrent_dropout,
            'bidirectional': bidirectional,
            'epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'validation_split': validation_split,
            'early_stopping_patience': early_stopping_patience,
            'reduce_lr_patience': reduce_lr_patience,
            'use_batch_norm': use_batch_norm,
            'use_attention': use_attention,
            'l2_reg': l2_reg,
            'scaler_type': scaler_type,
            **kwargs
        }
    
    def _create_sequences(self, data: np.ndarray, target: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences of data for LSTM input.
        
        Args:
            data: Input data with shape (n_samples, n_features).
            target: Target data with shape (n_samples, n_targets). If None, the last feature is used as target.
            
        Returns:
            Tuple of (X, y) where X has shape (n_sequences, sequence_length, n_features)
            and y has shape (n_sequences, n_targets).
        """
        X, y = [], []
        
        # If target is not provided, use the last column as target
        if target is None:
            target_data = data[:, -1:]
            feature_data = data[:, :-1]
            n_features = data.shape[1] - 1
        else:
            target_data = target
            feature_data = data
            n_features = data.shape[1]
        
        # Create sequences
        for i in range(len(feature_data) - self.sequence_length):
            X.append(feature_data[i:(i + self.sequence_length)])
            y.append(target_data[i + self.sequence_length])
        
        return np.array(X), np.array(y)
    
    def _build_model(self, input_shape: Tuple[int, int], n_outputs: int = 1) -> tf.keras.Model:
        """
        Build the LSTM model.
        
        Args:
            input_shape: Shape of the input data (sequence_length, n_features).
            n_outputs: Number of output units.
            
        Returns:
            Compiled Keras model.
        """
        model = Sequential()
        
        # Add LSTM layers
        for i, units in enumerate(self.units):
            return_sequences = (i < len(self.units) - 1)  # Only return sequences for intermediate layers
            
            # Add LSTM layer (or bidirectional LSTM)
            if self.bidirectional:
                lstm_layer = tf.keras.layers.Bidirectional(
                    LSTM(
                        units=units,
                        activation='tanh',
                        recurrent_activation='sigmoid',
                        dropout=self.dropout,
                        recurrent_dropout=self.recurrent_dropout,
                        return_sequences=return_sequences,
                        kernel_regularizer=l2(self.l2_reg) if self.l2_reg > 0 else None,
                        recurrent_regularizer=l2(self.l2_reg) if self.l2_reg > 0 else None,
                        bias_regularizer=l2(self.l2_reg) if self.l2_reg > 0 else None
                    )
                )
            else:
                lstm_layer = LSTM(
                    units=units,
                    activation='tanh',
                    recurrent_activation='sigmoid',
                    dropout=self.dropout,
                    recurrent_dropout=self.recurrent_dropout,
                    return_sequences=return_sequences,
                    kernel_regularizer=l2(self.l2_reg) if self.l2_reg > 0 else None,
                    recurrent_regularizer=l2(self.l2_reg) if self.l2_reg > 0 else None,
                    bias_regularizer=l2(self.l2_reg) if self.l2_reg > 0 else None
                )
            
            model.add(lstm_layer)
            
            # Add batch normalization if enabled
            if self.use_batch_norm and return_sequences:
                model.add(tf.keras.layers.BatchNormalization())
        
        # Add attention layer if enabled (simplified version)
        if self.use_attention and len(self.units) > 1:
            # Simple attention mechanism
            attention = tf.keras.layers.Attention()([model.output, model.output])
            model = tf.keras.models.Model(inputs=model.inputs, outputs=attention)
            model.add(tf.keras.layers.Flatten())
        
        # Add output layer
        model.add(Dense(n_outputs, activation='linear'))
        
        # Compile the model
        optimizer = Adam(learning_rate=self.learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    def fit(self, 
            X: Union[pd.DataFrame, np.ndarray], 
            y: Optional[Union[pd.Series, np.ndarray]] = None, 
            **kwargs) -> 'LSTMModel':
        """
        Fit the LSTM model to the training data.
        
        Args:
            X: Input features (n_samples, n_features) or time series data (n_samples,).
            y: Target values (n_samples,). If None, X is assumed to be a univariate time series.
            **kwargs: Additional arguments to pass to the fit method.
            
        Returns:
            Self for method chaining.
        """
        # Convert inputs to numpy arrays if they're pandas objects
        X_np = X.values if hasattr(X, 'values') else np.array(X)
        
        if y is not None:
            y_np = y.values if hasattr(y, 'values') else np.array(y)
            if len(y_np.shape) == 1:
                y_np = y_np.reshape(-1, 1)
        else:
            # If y is not provided, assume X is a univariate time series
            if len(X_np.shape) == 1:
                X_np = X_np.reshape(-1, 1)
            y_np = X_np
        
        # Store the number of features and targets
        self.n_features = X_np.shape[1] if len(X_np.shape) > 1 else 1
        self.n_targets = y_np.shape[1] if len(y_np.shape) > 1 else 1
        
        # Scale the data
        if self.scaler_type == 'standard':
            self.feature_scaler = StandardScaler()
            self.target_scaler = StandardScaler()
        else:  # default to minmax
            self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
            self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        
        # Fit and transform features
        X_scaled = self.feature_scaler.fit_transform(X_np)
        
        # Fit and transform targets
        y_scaled = self.target_scaler.fit_transform(y_np)
        
        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y_scaled)
        
        # Build the model
        self.model = self._build_model(
            input_shape=(self.sequence_length, self.n_features),
            n_outputs=self.n_targets
        )
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=self.early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=self.reduce_lr_patience,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        # Train the model
        self.history = self.model.fit(
            X_seq,
            y_seq,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=self.validation_split,
            callbacks=callbacks,
            verbose=1,
            **kwargs
        )
        
        self.is_trained = True
        
        # Calculate training metrics
        y_pred_scaled = self.model.predict(X_seq, verbose=0)
        y_pred = self.target_scaler.inverse_transform(y_pred_scaled)
        y_true = self.target_scaler.inverse_transform(y_seq)
        
        self.evaluate(y_true, y_pred, 'train')
        
        return self
    
    def predict(self, 
                X: Optional[Union[pd.DataFrame, np.ndarray]] = None, 
                steps: int = 1,
                **kwargs) -> np.ndarray:
        """
        Make predictions using the trained LSTM model.
        
        Args:
            X: Input features for prediction. If None, uses the last 'sequence_length' points from training data.
            steps: Number of time steps to forecast into the future.
            **kwargs: Additional arguments to pass to the predict method.
            
        Returns:
            Array of predicted values.
        """
        if not self.is_trained or self.model is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        
        if X is None and steps == 1:
            # If no input is provided and we only need one step ahead forecast,
            # use the last 'sequence_length' points from the training data
            if not hasattr(self, 'X_last'):
                raise ValueError("No input data provided for prediction.")
            
            X_scaled = self.feature_scaler.transform(self.X_last)
            X_seq = X_scaled[-self.sequence_length:].reshape(1, self.sequence_length, -1)
            
            # Make prediction
            y_pred_scaled = self.model.predict(X_seq, verbose=0)
            y_pred = self.target_scaler.inverse_transform(y_pred_scaled)[0]
            
            return y_pred
        
        elif X is not None:
            # If input data is provided, make predictions for each point
            X_np = X.values if hasattr(X, 'values') else np.array(X)
            
            # Scale the input data
            X_scaled = self.feature_scaler.transform(X_np)
            
            # Create sequences
            X_seq, _ = self._create_sequences(X_scaled)
            
            # Make predictions
            y_pred_scaled = self.model.predict(X_seq, verbose=0)
            y_pred = self.target_scaler.inverse_transform(y_pred_scaled)
            
            return y_pred
        
        else:
            # Multi-step forecasting
            if not hasattr(self, 'X_last'):
                raise ValueError("No input data provided for multi-step forecasting.")
            
            # Initialize with the last 'sequence_length' points from training data
            current_input = self.feature_scaler.transform(self.X_last)[-self.sequence_length:]
            predictions = []
            
            for _ in range(steps):
                # Reshape input for prediction
                X_seq = current_input.reshape(1, self.sequence_length, -1)
                
                # Make prediction
                y_pred_scaled = self.model.predict(X_seq, verbose=0)
                
                # Inverse transform the prediction
                y_pred = self.target_scaler.inverse_transform(y_pred_scaled)[0]
                predictions.append(y_pred)
                
                # Update input for next prediction
                if len(current_input) > 1:
                    # For multivariate case, we need to update the last row with the new prediction
                    # This is a simplified approach and may need adjustment based on your data
                    new_row = np.roll(current_input[-1], -1)
                    new_row[-1] = y_pred_scaled[0][0]  # Update the target variable
                    current_input = np.vstack([current_input[1:], new_row])
                else:
                    # For univariate case, just append the prediction
                    current_input = np.vstack([current_input[1:], y_pred_scaled[0]])
            
            return np.array(predictions)
    
    def evaluate(self, 
                 X: Optional[Union[pd.DataFrame, np.ndarray]] = None, 
                 y: Optional[Union[pd.Series, np.ndarray]] = None,
                 dataset_type: str = 'test') -> Dict[str, float]:
        """
        Evaluate the model on the given data.
        
        Args:
            X: Input features for evaluation.
            y: True target values for evaluation.
            dataset_type: Type of dataset ('train' or 'test').
            
        Returns:
            Dictionary of evaluation metrics.
        """
        if X is None or y is None:
            # If no data is provided, return the last evaluation metrics
            if dataset_type == 'train':
                return self.train_metrics
            else:
                return self.test_metrics
        
        # Make predictions
        y_pred = self.predict(X)
        
        # Convert to numpy arrays if they're pandas objects
        y_true = y.values if hasattr(y, 'values') else np.array(y)
        
        # Calculate metrics
        metrics = {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'mape': mean_absolute_percentage_error(y_true, y_pred) * 100,  # as percentage
            'r2': r2_score(y_true, y_pred)
        }
        
        # Store metrics
        if dataset_type == 'train':
            self.train_metrics = metrics
        else:
            self.test_metrics = metrics
        
        return metrics
    
    def save(self, filepath: str):
        """
        Save the model to disk.
        
        Args:
            filepath: Path to save the model to.
        """
        import joblib
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the Keras model
        model_path = filepath if filepath.endswith('.h5') else f"{filepath}.h5"
        self.model.save(model_path)
        
        # Save the rest of the model attributes
        attrs = {
            'name': self.name,
            'is_trained': self.is_trained,
            'train_metrics': self.train_metrics,
            'test_metrics': self.test_metrics,
            'params': self.params,
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'n_targets': self.n_targets,
            'feature_scaler': self.feature_scaler,
            'target_scaler': self.target_scaler
        }
        
        # Save attributes to a separate file
        joblib.dump(attrs, f"{filepath}_attrs.pkl")
        
        logger.info(f"Model saved to {model_path} and {filepath}_attrs.pkl")
    
    @classmethod
    def load(cls, filepath: str) -> 'LSTMModel':
        """
        Load a model from disk.
        
        Args:
            filepath: Path to load the model from.
            
        Returns:
            Loaded model instance.
        """
        import joblib
        
        # Load the Keras model
        model_path = filepath if filepath.endswith('.h5') else f"{filepath}.h5"
        model = load_model(model_path)
        
        # Load the attributes
        attrs = joblib.load(f"{filepath}_attrs.pkl")
        
        # Create a new instance
        instance = cls(**attrs['params'])
        
        # Set the attributes
        instance.model = model
        instance.name = attrs['name']
        instance.is_trained = attrs['is_trained']
        instance.train_metrics = attrs.get('train_metrics', {})
        instance.test_metrics = attrs.get('test_metrics', {})
        instance.sequence_length = attrs['sequence_length']
        instance.n_features = attrs['n_features']
        instance.n_targets = attrs['n_targets']
        instance.feature_scaler = attrs['feature_scaler']
        instance.target_scaler = attrs['target_scaler']
        
        logger.info(f"Model loaded from {model_path}")
        return instance
    
    def plot_training_history(self, figsize: Tuple[int, int] = (12, 6)):
        """
        Plot the training history (loss and metrics).
        
        Args:
            figsize: Figure size (width, height).
            
        Returns:
            Matplotlib Figure object.
        """
        if not hasattr(self, 'history'):
            raise RuntimeError("No training history available. Train the model first.")
        
        import matplotlib.pyplot as plt
        
        history = self.history.history
        epochs = range(1, len(history['loss']) + 1)
        
        plt.figure(figsize=figsize)
        
        # Plot training & validation loss
        plt.subplot(1, 2, 1)
        plt.plot(epochs, history['loss'], 'b-', label='Training Loss')
        if 'val_loss' in history:
            plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        
        # Plot training & validation MAE
        if 'mae' in history:
            plt.subplot(1, 2, 2)
            plt.plot(epochs, history['mae'], 'b-', label='Training MAE')
            if 'val_mae' in history:
                plt.plot(epochs, history['val_mae'], 'r-', label='Validation MAE')
            plt.title('Training and Validation MAE')
            plt.xlabel('Epochs')
            plt.ylabel('MAE')
            plt.legend()
        
        plt.tight_layout()
        return plt.gcf()
    
    def __str__(self) -> str:
        """
        String representation of the model.
        """
        return (
            f"LSTM(units={self.units}, "
            f"seq_len={self.sequence_length}, "
            f"dropout={self.dropout}, "
            f"bidirectional={self.bidirectional})"
        )
