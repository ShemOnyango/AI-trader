"""
Optimized Stacking Ensemble model for stock price prediction.
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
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
    from src.models.linear_model import LinearModel
    from src.models.random_forest_model import RandomForestModel
    from src.models.xgboost_model import XGBoostModel
except ImportError as e:
    print(f"Error importing modules: {e}")
    config = {'ML': {'train_test_split': 0.8}}
    from ..utils.logger import get_logger

logger = get_logger(__name__)

class EnsembleModel:
    """Optimized Stacking Ensemble model for stock price prediction."""
    
    def __init__(self, models_dir=None):
        self.model_type = 'ensemble_model'
        self.model = None
        self.preprocessor = None
        self.feature_columns = []
        self.target_column = 'close'
        self.data_type = 'stock'
        self.vs_currency = 'USD'
        self.metadata = {}
        
        # Set default model directory
        if models_dir is None or models_dir.endswith("models"):
            self.models_dir = os.path.join(root_dir, "models", self.model_type)
        else:
            self.models_dir = models_dir
            
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Initialize base models
        self.base_models = [
            ('linear', LinearModel()),
            ('rf', RandomForestModel()),
            ('xgb', XGBoostModel())
        ]
    
    def _prepare_data(self, df, target_shift=-1, features=None, test_size=0.2):
        """Optimized data preparation with vectorized operations"""
        # Efficient target creation and NaN handling
        target = df[self.target_column].shift(target_shift)
        valid_idx = target.notna()
        
        # Create target column efficiently
        df = df.loc[valid_idx].copy()
        df['target'] = target[valid_idx]
        
        # Select features
        if features is None:
            # Efficient numeric column selection
            numeric_cols = df.select_dtypes(include=np.number).columns
            features = [col for col in numeric_cols 
                        if col not in ['target', self.target_column]]
        
        # Split without shuffling for time series
        train_size = int(len(df) * (1 - test_size))
        X_train = df.iloc[:train_size][features]
        X_test = df.iloc[train_size:][features]
        y_train = df.iloc[:train_size]['target']
        y_test = df.iloc[train_size:]['target']
        
        return X_train, X_test, y_train, y_test, features
    
    def _train_base_model(self, model, symbol, features, df, X_train, y_train):
        """Train a single base model with precomputed data"""
        try:
            # Create a new instance of the model
            model_instance = model.__class__()
            
            # Train using precomputed data - FIXED: Ensure proper initialization and training
            if hasattr(model_instance, 'train_with_data') and callable(model_instance.train_with_data):
                model_instance.train_with_data(
                    df=df, 
                    features=features,
                    target_column='target',
                    data_type=self.data_type,
                    vs_currency=self.vs_currency
                )
                return model_instance
            else:
                # FIXED: Properly initialize and train the base model
                # Ensure the model is initialized with required parameters
                if isinstance(model_instance, LinearModel):
                    model_instance = LinearModel()
                elif isinstance(model_instance, RandomForestModel):
                    model_instance = RandomForestModel()
                elif isinstance(model_instance, XGBoostModel):
                    model_instance = XGBoostModel()
                
                # Prepare data specifically for the base model
                base_X_train, base_X_test, base_y_train, base_y_test, _ = self._prepare_data(
                    df, features=features
                )
                
                # Preprocessing for base model
                base_preprocessor = make_pipeline(
                    SimpleImputer(strategy='mean'),
                    StandardScaler()
                )
                base_X_train_processed = base_preprocessor.fit_transform(base_X_train)
                
                # Train the base model directly
                if hasattr(model_instance, 'model') and model_instance.model is not None:
                    model_instance.model.fit(base_X_train_processed, base_y_train)
                else:
                    # If model attribute doesn't exist, create and train directly
                    from sklearn.linear_model import LinearRegression
                    model_instance.model = LinearRegression()
                    model_instance.model.fit(base_X_train_processed, base_y_train)
                
                return model_instance
        except Exception as e:
            logger.error(f"Error training {type(model).__name__} for {symbol}: {e}")
            return None

    def _train_symbol(self, symbol, data, features=None):
        """Optimized training for a single symbol"""
        try:
            df = data[symbol]
            
            # Add technical indicators
            tech_analyzer = TechnicalAnalyzer(df)
            df = tech_analyzer.calculate_indicators()
            
            logger.info(f"Training Ensemble for {symbol}")
            # Prepare data once
            X_train, X_test, y_train, y_test, feature_columns = self._prepare_data(
                df, features=features
            )
            self.feature_columns = feature_columns
            
            # Preprocessing pipeline
            preprocessor = make_pipeline(
                SimpleImputer(strategy='mean'),
                StandardScaler()
            )
            X_train_processed = preprocessor.fit_transform(X_train)
            X_test_processed = preprocessor.transform(X_test)
            
            # Train base models sequentially to avoid thread conflicts
            base_estimators = []
            for name, model in self.base_models:
                model_instance = self._train_base_model(
                    model, symbol, feature_columns, df, X_train, y_train
                )
                if model_instance and hasattr(model_instance, 'model') and model_instance.model is not None:
                    base_estimators.append((name, model_instance.model))
                    logger.info(f"Trained base model {name} for {symbol}")
                else:
                    logger.error(f"Failed to train base model {name} for {symbol}")
                    return {'error': f'Base model {name} training failed'}
            
            # Create and train ensemble
            model = StackingRegressor(
                estimators=base_estimators,
                final_estimator=Ridge(),
                n_jobs=1  # Avoid nested parallelism
            )
            model.fit(X_train_processed, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test_processed)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Save model
            model_dir = os.path.join(self.models_dir, symbol)
            os.makedirs(model_dir, exist_ok=True)
            
            # Save model only
            with open(os.path.join(model_dir, 'model.pkl'), 'wb') as f:
                pickle.dump(model, f)

            # Save preprocessor
            with open(os.path.join(model_dir, 'preprocessor.pkl'), 'wb') as f:
                pickle.dump(preprocessor, f)
                
            metadata = {
                'model_type': self.model_type,
                'feature_columns': feature_columns,
                'target_column': self.target_column,
                'metrics': {
                    'mse': float(mse),
                    'rmse': float(rmse),
                    'mae': float(mae),
                    'r2': float(r2)
                },
                'data_type': self.data_type,
                'vs_currency': self.vs_currency if self.data_type == 'crypto' else None
            }
            
            with open(os.path.join(model_dir, 'metadata.json'), 'w') as f:
                json.dump(metadata, f, indent=4)
            
            logger.info(f"Trained {symbol} | R²: {r2:.4f}")
            return metadata
            
        except Exception as e:
            logger.error(f"Error training {symbol}: {e}")
            return {'error': str(e)}
    
    def train(self, symbols, features=None, period='5y', interval='1d', data_type='stock', vs_currency='USD'):
        """Optimized training without nested parallelism"""
        if not isinstance(symbols, list):
            symbols = [symbols]
        
        self.data_type = data_type
        self.vs_currency = vs_currency
        
        # Collect data only once for all symbols
        data_collector = MarketDataCollector()
        if data_type == 'crypto':
            data = data_collector.collect_crypto_data(
                symbols, vs_currency=vs_currency, period=period, interval=interval
            )
        else:
            data = data_collector.collect_historical_data(
                symbols, period=period, interval=interval
            )
            
        results = {}
        
        # Process symbols sequentially
        for symbol in symbols:
            if symbol not in data:
                logger.error(f"No data for {symbol}")
                results[symbol] = {'error': 'No data'}
                continue
            results[symbol] = self._train_symbol(symbol, data, features)
        
        return results
    
    def load(self, symbol):
        model_dir = os.path.join(self.models_dir, symbol)
        try:
            # Load model
            with open(os.path.join(model_dir, 'model.pkl'), 'rb') as f:
                self.model = pickle.load(f)

            # Load preprocessor
            with open(os.path.join(model_dir, 'preprocessor.pkl'), 'rb') as f:
                self.preprocessor = pickle.load(f)

            # Load metadata
            with open(os.path.join(model_dir, 'metadata.json'), 'r') as f:
                metadata = json.load(f)
                self.feature_columns = metadata['feature_columns']
                self.target_column = metadata.get('target_column', 'close')
                self.data_type = metadata.get('data_type', 'stock')
                self.vs_currency = metadata.get('vs_currency', 'USD')
            
            logger.info(f"Successfully loaded model for {symbol}")
            return True
        except Exception as e:
            logger.error(f"Error loading {symbol}: {e}")
            return False
    
    def predict(self, df):
        if not self.model or not self.preprocessor or not self.feature_columns:
            logger.error("Model not loaded")
            return None
        
        try:
            # Ensure technical indicators exist
            tech_analyzer = TechnicalAnalyzer(df)
            df = tech_analyzer.calculate_indicators()
            
            # Check for missing features
            missing = [f for f in self.feature_columns if f not in df.columns]
            if missing:
                logger.error(f"Missing features: {missing}")
                # Add missing features with default value 0
                for feature in missing:
                    df[feature] = 0.0
                
            # Get features
            X = df[self.feature_columns]
            
            # Preprocess
            X_processed = self.preprocessor.transform(X)
            
            # Make predictions
            predictions = self.model.predict(X_processed)
            
            # Return 1D array of predictions
            return predictions.flatten()
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return None

    def outputs_price_forecast(self) -> bool:
        return True

if __name__ == "__main__":
    try:
        logger.info("Starting Ensemble model testing...")
        
        # Initialize model
        ensemble = EnsembleModel()
        
        # === Test on stock data ===
        stock_symbols = ['AAPL', 'AMZN', 'GOOG', 'META', 'MSFT', 'TSLA']  # Start with just one symbol for debugging
        logger.info(f"Training on stock symbols: {stock_symbols}")
        stock_results = ensemble.train(
            symbols=stock_symbols,
            period='1y',  # Shorter period for faster testing
            interval='1d',
            data_type='stock'
        )
        print("\nStock Training Results:")
        print(json.dumps(stock_results, indent=4))
        
        for symbol in stock_symbols:
            test_ens = EnsembleModel()
            if test_ens.load(symbol):
                logger.info(f"Testing prediction for {symbol}")
                data_collector = MarketDataCollector()
                df = data_collector.collect_historical_data(
                    [symbol], period='1y', interval='1d'
                )[symbol]
                prediction = test_ens.predict(df)
                if prediction is not None:
                    print(f"\n[{symbol}] Prediction (last 5 values):")
                    print(prediction[-5:])
                else:
                    print(f"No prediction generated for {symbol}")
            else:
                print(f"Failed to load model for stock: {symbol}")
        
        # === Test on crypto data ===
        crypto_symbols = ['BTC', 'ETH']  # Reduced for testing
        logger.info(f"Training on crypto symbols: {crypto_symbols}")
        crypto_results = ensemble.train(
            symbols=crypto_symbols,
            period='1y',  # Shorter period for faster testing
            interval='1d',
            data_type='crypto',
            vs_currency='USD'
        )
        print("\nCrypto Training Results:")
        print(json.dumps(crypto_results, indent=4))
        
        for symbol in crypto_symbols:
            test_ens = EnsembleModel()
            if test_ens.load(symbol):
                logger.info(f"Testing prediction for {symbol}")
                data_collector = MarketDataCollector()
                df = data_collector.collect_crypto_data(
                    [symbol], vs_currency='USD', period='1y', interval='1d'
                )[symbol]
                prediction = test_ens.predict(df)
                if prediction is not None:
                    print(f"\n[{symbol}] Prediction (last 5 values):")
                    print(prediction[-5:])
                else:
                    print(f"No prediction generated for {symbol}")
            else:
                print(f"Failed to load model for crypto: {symbol}")
        
        logger.info("Ensemble model testing completed.")
        
    except Exception as e:
        logger.error(f"Error during main execution: {e}")