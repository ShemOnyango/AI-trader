"""
Linear Regression model for stock price prediction.
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV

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
    config = {'ML': {'train_test_split': 0.8}}
    from ..utils.logger import get_logger

logger = get_logger(__name__)


class LinearModel:
    """Linear Regression model for stock price prediction."""

    def __init__(self, models_dir=None):
        self.model_type = 'linear_model'
        self.model = None
        self.feature_columns = []
        self.target_column = 'close'
        self.data_type = 'stock'
        self.vs_currency = 'USD'
        self.metadata = {}

        # Set default model directory if not provided
        if models_dir is None or models_dir.endswith("models"):
            self.models_dir = os.path.join(root_dir, "models", self.model_type)
        else:
            self.models_dir = models_dir

        os.makedirs(self.models_dir, exist_ok=True)

    def _prepare_data(self, df, target_shift=-1, features=None, test_size=0.2):
        df = df.copy()
        # Create target variable
        df['target'] = df[self.target_column].shift(target_shift)
        df = df.dropna()

        # Select features
        if features is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            features = [col for col in numeric_cols if col not in ['target', self.target_column]]

        self.feature_columns = features

        # Prepare data
        X = df[features]
        y = df['target']

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False
        )

        return X_train, y_train, X_test, y_test

    def train(self, symbols, features=None, period='20y', interval='1d',
              data_type='stock', vs_currency='USD'):
        if not isinstance(symbols, list):
            symbols = [symbols]

        # Store asset type
        self.data_type = data_type
        self.vs_currency = vs_currency

        # Get data
        data_collector = MarketDataCollector()
        results = {}

        for symbol in symbols:
            if data_type == 'crypto':
                data = data_collector.collect_crypto_data(
                    [symbol], vs_currency=vs_currency, period=period, interval=interval
                )
            else:
                data = data_collector.collect_historical_data(
                    [symbol], period=period, interval=interval
                )
            
            if symbol not in data:
                logger.error(f"No data for {symbol}")
                results[symbol] = {'error': 'No data'}
                continue

            df = data[symbol]
            tech_analyzer = TechnicalAnalyzer(df)
            df = tech_analyzer.calculate_indicators()

            logger.info(f"Training Linear Regression for {symbol}")
            try:
                X_train, y_train, X_test, y_test = self._prepare_data(
                    df, features=features
                )

                # Create pipeline with scaling and regression
                pipeline = make_pipeline(
                    StandardScaler(),
                    Ridge()
                )

                # Hyperparameter tuning
                param_grid = {
                    'ridge__alpha': [0.01, 0.1, 1.0, 10.0]
                }

                grid_search = GridSearchCV(
                    pipeline,
                    param_grid,
                    cv=5,
                    scoring='neg_mean_squared_error'
                )
                grid_search.fit(X_train, y_train)

                best_estimator = grid_search.best_estimator_

                # Evaluate
                y_pred = best_estimator.predict(X_test)
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)

                # Save model
                model_dir = os.path.join(self.models_dir, symbol)
                os.makedirs(model_dir, exist_ok=True)

                # Save the model object directly
                with open(os.path.join(model_dir, 'model.pkl'), 'wb') as f:
                    pickle.dump(best_estimator, f)

                # Save metadata
                metadata = {
                    'model_type': 'linear_regression',
                    'feature_columns': self.feature_columns,
                    'target_column': self.target_column,
                    'metrics': {
                        'mse': float(mse),
                        'rmse': float(rmse),
                        'mae': float(mae),
                        'r2': float(r2)
                    },
                    'best_params': grid_search.best_params_,
                    'data_type': data_type,
                    'vs_currency': vs_currency if data_type == 'crypto' else None
                }

                with open(os.path.join(model_dir, 'metadata.json'), 'w') as f:
                    json.dump(metadata, f, indent=4)

                logger.info(f"Trained {symbol} | R²: {r2:.4f}")
                results[symbol] = metadata

            except Exception as e:
                logger.error(f"Error training {symbol}: {e}")
                results[symbol] = {'error': str(e)}

        return results

    def load(self, symbol):
        try:
            model_dir = os.path.join(self.models_dir, symbol)
            model_path = os.path.join(model_dir, 'model.pkl')
            metadata_path = os.path.join(model_dir, 'metadata.json')

            if not os.path.exists(model_path):
                logger.error(f"Model file not found: {model_path}")
                return False

            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)

            if not hasattr(self.model, 'predict'):
                logger.error(f"Loaded object is not a valid model. Type: {type(self.model)}")
                return False

            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                    self.feature_columns = metadata.get('feature_columns', [])
                    self.target_column = metadata.get('target_column', 'close')
                    self.prediction_horizon = metadata.get('prediction_horizon', 1)
                    self.data_type = metadata.get('data_type', 'stock')
                    self.vs_currency = metadata.get('vs_currency', 'USD')
            else:
                logger.warning(f"Metadata not found for {symbol}")

            logger.info(f"Successfully loaded model for {symbol}")
            return True

        except Exception as e:
            logger.error(f"Load failed: {e}")
            return False

    def predict(self, df):
        # Validate model before prediction
        if self.model is None:
            logger.error("Prediction failed: No model loaded")
            return None

        if not hasattr(self.model, 'predict'):
            logger.error(f"Model object is invalid for prediction. Type: {type(self.model)}")
            return None

        try:
            # Ensure technical indicators exist
            tech_analyzer = TechnicalAnalyzer(df)
            df = tech_analyzer.calculate_indicators()

            # Check for missing features
            if self.feature_columns is None:
                logger.error("Feature columns not defined")
                return None

            missing = [f for f in self.feature_columns if f not in df.columns]
            if missing:
                logger.error(f"Missing features: {missing}")
                return None

            # Filter features and convert to float
            X = df[self.feature_columns].astype(np.float64)
            
            # Handle NaNs more robustly
            X_clean = X.copy().ffill().bfill()
            
            # Verify we have valid data
            if X_clean.isnull().any().any():
                logger.error("Still have NaN values after cleaning")
                return None

            logger.info(f"Predicting with {len(X_clean)} samples")
            predictions = self.model.predict(X_clean)

            # Return 1D array of predictions
            return predictions.flatten()

        except Exception as e:
            logger.error(f"Prediction error: {e}", exc_info=True)
            return None
    
    def outputs_price_forecast(self) -> bool:
        return True

if __name__ == "__main__":
    try:
        logger.info("Starting Linear Regression model testing...")

        lm = LinearModel()

        # === Test on stock data ===
        stock_symbols = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'TSLA']
        stock_results = lm.train(
            symbols=stock_symbols,
            period='10y',
            interval='1d',
            data_type='stock'
        )
        print("\nStock Training Results:")
        print(json.dumps(stock_results, indent=4))

        for symbol in stock_symbols:
            test_lm = LinearModel()
            if test_lm.load(symbol):
                data_collector = MarketDataCollector()
                df = data_collector.collect_historical_data(
                    [symbol], period='20y', interval='1d'
                )[symbol]
                prediction = test_lm.predict(df)
                if prediction is not None:
                    print(f"\n[{symbol}] Prediction (last 5 values):")
                    print(prediction[-5:])
                else:
                    print(f"No prediction generated for {symbol}")
            else:
                print(f"Failed to load model for stock: {symbol}")

        # === Test on crypto data ===
        crypto_symbols = ['BTC', 'ETH']
        crypto_results = lm.train(
            symbols=crypto_symbols,
            period='10y',
            interval='1d',
            data_type='crypto',
            vs_currency='USD'
        )
        print("\nCrypto Training Results:")
        print(json.dumps(crypto_results, indent=4))

        for symbol in crypto_symbols:
            test_lm = LinearModel()
            if test_lm.load(symbol):
                data_collector = MarketDataCollector()
                df = data_collector.collect_crypto_data(
                    [symbol], vs_currency='USD', period='20y', interval='1d'
                )[symbol]
                prediction = test_lm.predict(df)
                if prediction is not None:
                    print(f"\n[{symbol}] Prediction (last 5 values):")
                    print(prediction[-5:])
                else:
                    print(f"No prediction generated for {symbol}")
            else:
                print(f"Failed to load model for crypto: {symbol}")

        logger.info("Linear Regression model testing completed.")

    except Exception as e:
        logger.error(f"Error during main execution: {e}")