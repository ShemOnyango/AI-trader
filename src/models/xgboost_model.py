"""Optimized XGBoost model for stock price prediction."""
import os
import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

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

class XGBoostModel:
    """Optimized XGBoost model for stock price prediction."""
    
    def __init__(self, models_dir=None):
        self.model_type = 'xgboost_model'
        self.model = None
        self.scaler = None
        self.feature_columns = []
        self.target_column = 'close'
        self.data_type = 'stock'
        self.vs_currency = 'USD'
        self.metadata = {}
        self.prediction_horizon = 1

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
        
        # Ensure we have required features
        required_features = [
            'close', 'volume', 'sma_20', 'sma_50', 'rsi_14', 
            'macd', 'bb_middle', 'bb_upper', 'bb_lower', 'atr_14',
            'adx_14', 'vwap', 'return', 'volatility_21'
        ]
        
        # Add missing features with default values
        for feature in required_features:
            if feature not in features and feature in df.columns:
                features.append(feature)
        
        self.feature_columns = features

        # Prepare data
        X = df[features]
        y = df['target']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False
        )
        
        return X_train, y_train, X_test, y_test

    def train(self, symbols, features=None, period='10y', interval='1d', 
              data_type='stock', vs_currency='USD'):
        if not isinstance(symbols, list):
            symbols = [symbols]
        
        # Store asset type
        self.data_type = data_type
        self.vs_currency = vs_currency
        
        # Get data
        data_collector = MarketDataCollector()
        results = {}
        
        if data_type == 'crypto':
            data = data_collector.collect_crypto_data(
                symbols, vs_currency=vs_currency, period=period, interval=interval
            )
        else:
            data = data_collector.collect_historical_data(
                symbols, period=period, interval=interval
            )
        
        for symbol in symbols:
            if symbol not in data:
                logger.error(f"No data for {symbol}")
                results[symbol] = {'error': 'No data'}
                continue
                
            df = data[symbol]
            tech_analyzer = TechnicalAnalyzer(df)
            df = tech_analyzer.calculate_indicators()
            
            logger.info(f"Training XGBoost for {symbol}")
            try:
                X_train, y_train, X_test, y_test = self._prepare_data(
                    df, features=features
                )
                
                # Scale features
                self.scaler = StandardScaler()
                X_train_scaled = self.scaler.fit_transform(X_train)
                X_test_scaled = self.scaler.transform(X_test)
                
                # Model with hyperparameter tuning
                model = XGBRegressor(objective='reg:squarederror', random_state=42)
                param_grid = {
                    'n_estimators': [100, 200],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1],
                    'gamma': [0, 0.1],
                    'subsample': [0.8, 1.0]
                }
                
                grid_search = GridSearchCV(
                    model,
                    param_grid,
                    cv=5,
                    scoring='neg_mean_squared_error',
                    n_jobs=-1,
                    verbose=1
                )
                grid_search.fit(X_train_scaled, y_train)
                
                best_model = grid_search.best_estimator_
                
                # Evaluate
                y_pred = best_model.predict(X_test_scaled)
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                # Feature importance
                importance = best_model.feature_importances_
                feature_importance = {col: float(imp) for col, imp in zip(self.feature_columns, importance)}
                
                # Save model
                model_dir = os.path.join(self.models_dir, symbol)
                os.makedirs(model_dir, exist_ok=True)
                
                # Save model and scaler together
                model_data = {
                    'model': best_model,
                    'scaler': self.scaler
                }
                joblib.dump(model_data, os.path.join(model_dir, 'model.joblib'))
                
                # Metadata
                metadata = {
                    'model_type': self.model_type,
                    'feature_columns': self.feature_columns,
                    'target_column': self.target_column,
                    'metrics': {
                        'mse': float(mse),
                        'rmse': float(rmse),
                        'mae': float(mae),
                        'r2': float(r2)
                    },
                    'feature_importance': feature_importance,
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
        """
        Load the XGBoost model for a given symbol.
        Args:
            symbol (str): Ticker symbol
        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        try:
            model_dir = os.path.join(self.models_dir, symbol)
            model_path = os.path.join(model_dir, 'model.joblib')
            metadata_path = os.path.join(model_dir, 'metadata.json')
            
            if not os.path.exists(model_path):
                logger.error(f"Model file not found: {model_path}")
                return False
            
            # Load model and scaler
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            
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
            
            logger.info(f"Loaded model for {symbol}")
            return True
        except Exception as e:
            logger.error(f"Error loading {symbol}: {e}")
            return False

    def predict(self, df):
        """Make predictions with loaded model."""
        if self.model is None or self.scaler is None:
            logger.error("Model or scaler not loaded")
            return None

        try:
            # Ensure technical indicators exist
            tech_analyzer = TechnicalAnalyzer(df)
            df = tech_analyzer.calculate_indicators()
            
            # Check for missing features
            missing = [f for f in self.feature_columns if f not in df.columns]
            if missing:
                logger.warning(f"Missing features: {missing}")
                # Add missing features with default value 0
                for feature in missing:
                    df[feature] = 0.0
            
            # Get features
            X = df[self.feature_columns]
            
            # Scale features
            X_scaled = self.scaler.transform(X)
            
            # Make predictions
            predictions = self.model.predict(X_scaled)
            
            # Return 1D array of predictions
            return predictions.flatten()
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            return None

    def outputs_price_forecast(self) -> bool:
        return True

if __name__ == "__main__":
    xgb_model = XGBoostModel()
    
    # Train and test on stock symbols
    stock_symbols = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'TSLA']
    print("Training stock models...")
    stock_results = xgb_model.train(
        symbols=stock_symbols,
        period='5y',
        interval='1d',
        data_type='stock'
    )
    print("Stock Training Results:")
    print(json.dumps(stock_results, indent=4))

    # Train and test on crypto symbols
    crypto_symbols = ['BTC', 'ETH']
    print("\nTraining crypto models...")
    crypto_results = xgb_model.train(
        symbols=crypto_symbols,
        period='5y',
        interval='1d',
        data_type='crypto',
        vs_currency='USD'
    )
    print("Crypto Training Results:")
    print(json.dumps(crypto_results, indent=4))
    
    # Test loading and prediction
    for symbol in stock_symbols + crypto_symbols:
        test_model = XGBoostModel()
        if test_model.load(symbol):
            data_collector = MarketDataCollector()
            if test_model.data_type == 'crypto':
                df = data_collector.collect_crypto_data(
                    [symbol], vs_currency='USD', period='1y', interval='1d'
                )[symbol]
            else:
                df = data_collector.collect_historical_data(
                    [symbol], period='1y', interval='1d'
                )[symbol]
            
            tech_analyzer = TechnicalAnalyzer(df)
            df = tech_analyzer.calculate_indicators()
            
            predictions = test_model.predict(df)
            if predictions is not None:
                print(f"\nPredictions for {symbol} (last 5):")
                print(predictions[-5:])
            else:
                print(f"Prediction failed for {symbol}")
        else:
            print(f"Failed to load model for {symbol}")