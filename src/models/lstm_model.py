"""LSTM model for stock price prediction.

This module implements a Long Short-Term Memory (LSTM) neural network
for predicting stock prices.
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

import tensorflow as tf
from keras.models import Sequential, load_model
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping, ModelCheckpoint

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Set up paths
root_dir = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.append(str(root_dir))

try:
    import config
    from src.utils.logger import get_logger
    from src.data_collection.market_data import MarketDataCollector
    from src.analysis.technical import TechnicalAnalyzer
except ImportError as e:
    print(f"Error importing modules: {e}")
    # If config not found, use default values
    config = {'ML': {'train_test_split': 0.8, 'validation_size': 0.1}}
    from ..utils.logger import get_logger

logger = get_logger(__name__)


class LSTMModel:
    """LSTM model for stock price prediction."""
    
    def __init__(self, models_dir=None):
        """
        Initialize the LSTM model.
        
        Args:
            models_dir (str): Directory to save models
        """
        self.model_type = 'lstm'
        self.model = None
        self.scaler = None
        self.feature_scaler = None
        self.lookback = 60  # Number of time steps to look back
        self.feature_columns = None
        self.data_type = 'stock'  # Default asset type
        self.vs_currency = 'USD'  # Default currency for crypto
        self.metadata = {}

        # Set default model directory if not provided
        if models_dir is None:
            self.models_dir = os.path.join(root_dir, "models", self.model_type)
        else:
            self.models_dir = models_dir
        
        os.makedirs(self.models_dir, exist_ok=True)
    
    def get_lookback_period(self):
        """Get the required lookback period for predictions"""
        return self.lookback
    
    def _prepare_data(self, df, target_column='close', features=None, test_size=0.2):
        """
        Prepare data for LSTM model.
        
        Args:
            df (pd.DataFrame): DataFrame with market data
            target_column (str): Column to predict
            features (list): List of feature columns to use
            test_size (float): Proportion of data to use for testing
            
        Returns:
            tuple: (X_train, y_train, X_test, y_test, scaler)
        """
        
        try:
            # Create a clean copy of the DataFrame
            df = df.copy()
            
            # Handle infinite values and missing data
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.ffill().bfill().dropna()
            
            if df.empty:
                logger.error("DataFrame is empty after cleaning")
                return None
                
            # Calculate technical indicators if needed
            if features is None:
                tech_analyzer = TechnicalAnalyzer(df)
                df = tech_analyzer.calculate_indicators()
                
                # Default feature set
                possible_features = [
                    'close', 'volume', 'sma_20', 'ema_12', 'rsi_14', 
                    'bb_upper', 'bb_lower', 'macd'
                ]
                features = [f for f in possible_features if f in df.columns]
                
                if not features:
                    logger.error("No valid features found after indicator calculation")
                    return None
            
            # Store feature columns
            self.feature_columns = features
            
            # Create feature DataFrame
            data = df[features].copy()
            
            # Scale the target column
            target_data = df[[target_column]].values
            target_scaler = MinMaxScaler(feature_range=(0, 1))
            target_scaled = target_scaler.fit_transform(target_data)
            
            # Scale the features
            feature_scaler = MinMaxScaler(feature_range=(0, 1))
            data_scaled = feature_scaler.fit_transform(data)
            
            # Convert to float32 for TensorFlow compatibility
            data_scaled = data_scaled.astype(np.float32)
            target_scaled = target_scaled.astype(np.float32)
            
            # Save scalers
            self.scaler = target_scaler
            self.feature_scaler = feature_scaler
            
            # Create sequences
            X, y = self._create_sequences(data_scaled, target_scaled, self.lookback)
            if len(X) == 0 or len(y) == 0:
                logger.error("No valid sequences created")
                return None
            
            # Split into train and test sets
            train_size = int(len(X) * (1 - test_size))
            if train_size < 10:  # Ensure minimum training samples
                logger.error(f"Insufficient training data: {train_size} samples")
                return None
                
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            return X_train, y_train, X_test, y_test
        
        except Exception as e:
            logger.error(f"Error in data preparation: {e}")
            return None
    
    def _create_sequences(self, data, target, lookback):
        """
        Create sequences for LSTM model.
        
        Args:
            data (np.array): Scaled feature data
            target (np.array): Scaled target data
            lookback (int): Number of time steps to look back
            
        Returns:
            tuple: (X, y) where X is sequence data and y is target values
        """
        X, y = [], []
        for i in range(lookback, len(data)):
            # Skip sequences with NaNs or infinite values
            if (np.isnan(data[i-lookback:i]).any() or 
                np.isnan(target[i]) or
                np.isinf(data[i-lookback:i]).any() or
                np.isinf(target[i])):
                continue
                
            X.append(data[i-lookback:i])
            y.append(target[i])
        
        return np.array(X), np.array(y)
    
    def build_model(self, input_shape):
        """
        Build LSTM model.
        
        Args:
            input_shape (tuple): Shape of input data (lookback, features)
            
        Returns:
            tensorflow.keras.models.Sequential: LSTM model
        """
        model = Sequential()
        
        # LSTM layers
        model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
        model.add(Dropout(0.2))
        model.add(LSTM(units=50, return_sequences=True))
        model.add(Dropout(0.2))
        model.add(LSTM(units=50))
        model.add(Dropout(0.2))
        
        # Output layer
        model.add(Dense(units=1))
        
        # Compile model
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        return model
    
    def train(self, symbols, features=None, period='10y', interval='1d', 
              data_type='stock', vs_currency='USD', **kwargs):
        """
        Train the LSTM model for stocks or crypto.
        
        Args:
            symbols (list): List of ticker symbols
            features (list): List of features to use
            period (str): Period to train on
            interval (str): Data interval
            data_type (str): 'stock' or 'crypto'
            vs_currency (str): Currency for crypto (e.g., 'USD')
            
        Returns:
            dict: Training results per symbol
        """
        if not isinstance(symbols, list):
            symbols = [symbols]
        
        # Store asset type info
        self.data_type = data_type
        self.vs_currency = vs_currency
        
        # Get data
        data_collector = MarketDataCollector()
        
        # Calculate required data period (add buffer for technical indicators)
        required_days = self.lookback * 3  # 3x lookback for train/test split
        period_adjusted = f"{int(required_days/252)+1}y" if 'd' in interval else period
        
        if data_type == 'crypto':
            data = data_collector.collect_crypto_data(
                symbols, vs_currency=vs_currency, period=period_adjusted, interval=interval
            )
        else:
            data = data_collector.collect_historical_data(
                symbols, period=period_adjusted, interval=interval
            )
        
        results = {}
        
        for symbol in symbols:
            if symbol not in data or data[symbol] is None:
                logger.error(f"No data available for {symbol}")
                results[symbol] = {'error': 'No data available'}
                continue
            
            df = data[symbol]
            
            logger.info(f"Training LSTM model for {symbol}")
            
            try:
                if len(df) < 2 * self.lookback:  # Need enough for train/test
                    logger.error(f"Insufficient data for {symbol} (needed: {2*self.lookback}, available: {len(df)})")
                    results[symbol] = {'error': 'Insufficient data'}
                    continue
                
                # Prepare data
                prepared_data = self._prepare_data(df, features=features)
                if prepared_data is None:
                    logger.error(f"Data preparation failed for {symbol}")
                    results[symbol] = {'error': 'Data preparation failed'}
                    continue

                X_train, y_train, X_test, y_test = prepared_data

                # Build model
                input_shape = (X_train.shape[1], X_train.shape[2])
                self.model = self.build_model(input_shape)
                
                # Create model directory
                model_dir = os.path.join(self.models_dir, symbol)
                os.makedirs(model_dir, exist_ok=True)
                
                # Define callbacks
                callbacks = [
                    EarlyStopping(patience=10, restore_best_weights=True),
                    ModelCheckpoint(
                        filepath=os.path.join(model_dir, 'model.h5'),
                        save_best_only=True
                    )
                ]
                
                # Train model
                history = self.model.fit(
                    X_train, y_train,
                    epochs=100,
                    batch_size=32,
                    validation_split=0.2,
                    callbacks=callbacks,
                    verbose=1
                )
                
                # Evaluate model
                y_pred = self.predict_raw(X_test)
                
                # Calculate metrics
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                # Create metadata
                metrics = {
                    'mse': float(mse),
                    'rmse': float(rmse),
                    'mae': float(mae),
                    'r2': float(r2)
                }
                
                # Save unified metadata
                metadata = {
                    'model_type': 'lstm',
                    'feature_columns': self.feature_columns,
                    'lookback': self.lookback,
                    'metrics': metrics,
                    'r_squared': r2,
                    'data_type': data_type,
                    'vs_currency': vs_currency if data_type == 'crypto' else None,
                    'metrics': metrics
                }

                self.metadata = metadata
                
                # Save metadata
                with open(os.path.join(model_dir, 'metadata.json'), 'w') as f:
                    json.dump(metadata, f, indent=4)
                
                # Save scalers
                with open(os.path.join(model_dir, 'target_scaler.pkl'), 'wb') as f:
                    pickle.dump(self.scaler, f)
                
                with open(os.path.join(model_dir, 'feature_scaler.pkl'), 'wb') as f:
                    pickle.dump(self.feature_scaler, f)
                
                # Save model
                self.model.save(os.path.join(model_dir, 'model.h5'))
                
                # Log results
                logger.info(f"LSTM model for {symbol} trained successfully")
                logger.info(f"  MSE: {mse:.4f}")
                logger.info(f"  RMSE: {rmse:.4f}")
                logger.info(f"  MAE: {mae:.4f}")
                logger.info(f"  R²: {r2:.4f}")
                
                # Store results
                results[symbol] = metadata
            
            except Exception as e:
                logger.error(f"Error training LSTM model for {symbol}: {e}")
                results[symbol] = {'error': str(e)}
        
        return results
    
    def load(self, symbol):
        """
        Load a trained model for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        model_dir = os.path.join(self.models_dir, symbol)
        
        try:
            # Load model
            model_path = os.path.join(model_dir, 'model.h5')
            self.model = load_model(model_path)
            self.model.compile(optimizer='adam', loss='mean_squared_error')
            
            # Load metadata
            with open(os.path.join(model_dir, 'metadata.json'), 'r') as f:
                metadata = json.load(f)
                self.feature_columns = metadata['feature_columns']
                self.lookback = metadata['lookback']
                self.metadata = metadata

            # Load scalers
            with open(os.path.join(model_dir, 'target_scaler.pkl'), 'rb') as f:
                self.scaler = pickle.load(f)
            
            with open(os.path.join(model_dir, 'feature_scaler.pkl'), 'rb') as f:
                self.feature_scaler = pickle.load(f)
            
            logger.info(f"LSTM model for {symbol} loaded successfully")
            return True
        
        except Exception as e:
            logger.error(f"Error loading LSTM model for {symbol}: {e}")
            return False

    def load_from_paths(self, model_path, scaler_path, metadata_path):
        """
        Alternative loading method for MLStrategy compatibility.
        
        Args:
            model_path (str): Path to model file
            scaler_path (str): Path to feature scaler file
            metadata_path (str): Path to metadata file
            
        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        try:
            # Load model
            self.model = load_model(model_path)
            self.model.compile(optimizer='adam', loss='mean_squared_error')
            
            # Load metadata
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self.feature_columns = metadata['feature_columns']
                self.lookback = metadata['lookback']
                self.metadata = metadata

            # Load feature scaler
            with open(scaler_path, 'rb') as f:
                self.feature_scaler = pickle.load(f)
            
            # Load target scaler from same directory
            target_scaler_path = os.path.join(os.path.dirname(scaler_path), 'target_scaler.pkl')
            with open(target_scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            
            logger.info(f"LSTM model loaded successfully from paths")
            return True
        except Exception as e:
            logger.error(f"Load from paths failed: {e}")
            return False
    
    def predict(self, df, target_column='close'):
        """
        Make price predictions using the trained LSTM model.
        
        Args:
            df (pd.DataFrame): Input data with features
            target_column (str): Column to predict (default 'close')
            
        Returns:
            np.array: Array of predictions
        """
        if self.model is None:
            logger.error("Model not trained or loaded")
            return None

        if self.feature_columns is None:
            logger.error("Feature columns not defined")
            return None

        try:
            # Create a copy and clean data
            df = df.copy()
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.ffill().bfill().dropna()

            if df.empty:
                logger.error("DataFrame is empty after cleaning")
                return None

            # Check for required features
            missing_features = [f for f in self.feature_columns if f not in df.columns]
            if missing_features:
                logger.info("Calculating missing technical indicators")
                tech_analyzer = TechnicalAnalyzer(df)
                df = tech_analyzer.calculate_indicators()
                df = df.replace([np.inf, -np.inf], np.nan)
                df = df.ffill().bfill().dropna()
                
                # Re-check for missing features
                missing_features = [f for f in self.feature_columns if f not in df.columns]
                if missing_features:
                    logger.error(f"Still missing features after indicator calculation: {missing_features}")
                    return None

            if df.empty:
                logger.error("DataFrame empty after indicator calculation")
                return None

            # Prepare full-length prediction array
            full_predictions = np.full(len(df), np.nan)
            feature_data = df[self.feature_columns]

            # Scale features in one batch
            try:
                feature_data_scaled = self.feature_scaler.transform(feature_data)
            except ValueError as e:
                logger.error(f"Feature scaling failed: {e}")
                return None

            # Vectorized sequence creation
            if len(feature_data_scaled) >= self.lookback:
                # Create all sequences at once
                sequences = []
                valid_indices = []
                for i in range(self.lookback, len(feature_data_scaled) + 1):
                    sequence = feature_data_scaled[i - self.lookback:i]
                    if sequence.shape[0] == self.lookback:
                        sequences.append(sequence)
                        valid_indices.append(i - 1)  # Store index to update

                if sequences:
                    # Convert to 3D tensor in one operation
                    X = np.array(sequences).astype(np.float32)
                    
                    # Batch prediction
                    predictions_scaled = self.model.predict(X, verbose=0)
                    
                    # Inverse transform in one batch
                    predictions = self.scaler.inverse_transform(predictions_scaled)
                    
                    # Update full predictions array
                    for idx, pred in zip(valid_indices, predictions.flatten()):
                        full_predictions[idx] = pred

            return full_predictions

        except Exception as e:
            logger.error(f"Prediction error: {e}", exc_info=True)
            return np.full(len(df), np.nan)

    def predict_raw(self, X):
        """
        Raw prediction on preprocessed sequences.
        Used during training to evaluate test set.
        """
        try:
            if self.model is None:
                logger.error("Model not loaded")
                return None
            predictions_scaled = self.model.predict(X, verbose=0)
            predictions = self.scaler.inverse_transform(predictions_scaled)
            return predictions.flatten()
        except Exception as e:
            logger.error(f"Error during raw prediction: {e}")
            return None

    def outputs_price_forecast(self) -> bool:
        """Indicates if this model outputs price forecasts"""
        return True


if __name__ == "__main__":
    try:
        logger.info("Starting LSTM model testing...")
        
        lstm = LSTMModel()
        
        # === Test on stock data ===
        stock_symbols = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'TSLA', 'META', 'NFLX']
        stock_results = lstm.train(
            symbols=stock_symbols,
            period='5y',
            interval='1d',
            data_type='stock'
        )
        print("\nStock Training Results:")
        print(json.dumps(stock_results, indent=4))
        
        for symbol in stock_symbols:
            test_lstm = LSTMModel()
            if test_lstm.load(symbol):
                data_collector = MarketDataCollector()
                df = data_collector.collect_historical_data(
                    [symbol], period='10y', interval='1d'
                )[symbol]
                prediction = test_lstm.predict(df)
                if prediction is not None:
                    print(f"\n[{symbol}] Prediction (last 5 values):")
                    print(prediction[-5:])
                else:
                    print(f"No prediction generated for {symbol}")
            else:
                print(f"Failed to load model for stock: {symbol}")
        
        # === Test on crypto data ===
        crypto_symbols = ['BTC', 'ETH']
        crypto_results = lstm.train(
            symbols=crypto_symbols,
            period='5y',
            interval='1d',
            data_type='crypto',
            vs_currency='USD'
        )
        print("\nCrypto Training Results:")
        print(json.dumps(crypto_results, indent=4))
        
        for symbol in crypto_symbols:
            test_lstm = LSTMModel()
            if test_lstm.load(symbol):
                data_collector = MarketDataCollector()
                df = data_collector.collect_crypto_data(
                    [symbol], vs_currency='USD', period='10y', interval='1d'
                )[symbol]
                prediction = test_lstm.predict(df)
                if prediction is not None:
                    print(f"\n[{symbol}] Prediction (last 5 values):")
                    print(prediction[-5:])
                else:
                    print(f"No prediction generated for {symbol}")
            else:
                print(f"Failed to load model for crypto: {symbol}")
        
        logger.info("LSTM model testing completed.")
        
    except Exception as e:
        logger.error(f"Error during main execution: {e}")