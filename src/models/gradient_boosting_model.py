# src/models/gradient_boosting_model.py

"""
Optimized Gradient Boosting model for stock price prediction.
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from joblib import Parallel, delayed
import time

# Set up paths
root_dir = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.append(str(root_dir))

from src.utils.logger import get_logger
logger = get_logger(__name__)

class GradientBoostingModel:
    """Optimized Gradient Boosting model for stock price prediction."""
    
    def __init__(self, models_dir=None):
        """
        Initialize the Gradient Boosting model class.

        Args:
            models_dir (str, optional): Path to the directory where models are stored.
        """
        self.model_type = 'gradient_boosting_model'
        self.model = None
        self.scaler = None
        self.feature_columns = []
        self.target_column = 'close'
        self.metadata = {}

        # Set default model directory if not provided
        if models_dir is None:
            # Assumes root_dir is defined globally or imported
            self.models_dir = os.path.join(root_dir, "models", self.model_type)
        else:
            self.models_dir = models_dir

    
    def _prepare_data(self, df, target_shift=-1, features=None, test_size=0.2):
        """
        Prepare data for model training/testing.
        Returns (X_train, y_train, X_test, y_test, feature_columns)
        """
        df = df.copy()
        df['target'] = df[self.target_column].shift(target_shift)
        df = df.dropna()
        
        if features is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            features = [col for col in numeric_cols if col not in ['target', self.target_column]]
        
        X = df[features]
        y = df['target']
        
        # Time-series split
        train_size = int(len(X) * (1 - test_size))
        return (
            X.iloc[:train_size], 
            X.iloc[train_size:],
            y.iloc[:train_size],
            y.iloc[train_size:],
            features
        )

    def _train_single_symbol(self, symbol, df, features, n_iter, cv, n_jobs_model):
        """Train and save model for a single symbol."""
        try:
            logger.info(f"Started training: {symbol}")
            start_time = time.time()
            
            # Prepare data
            X_train, X_test, y_train, y_test, feature_columns = self._prepare_data(
                df, features=features
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Hyperparameter tuning with RandomizedSearch
            model = GradientBoostingRegressor(random_state=42)
            
            param_dist = {
                'n_estimators': [100, 150, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 4, 5],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
            
            random_search = RandomizedSearchCV(
                model,
                param_distributions=param_dist,
                n_iter=n_iter,
                cv=cv,
                scoring='neg_mean_squared_error',
                n_jobs=n_jobs_model,
                verbose=0
            )
            
            random_search.fit(X_train_scaled, y_train)
            best_model = random_search.best_estimator_
            
            # Evaluate
            y_pred = best_model.predict(X_test_scaled)
            metrics = {
                'mse': float(mean_squared_error(y_test, y_pred)),
                'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
                'mae': float(mean_absolute_error(y_test, y_pred)),
                'r2': float(r2_score(y_test, y_pred))
            }
            
            # Feature importance
            importance = best_model.feature_importances_
            feature_importance = {col: float(imp) for col, imp in zip(feature_columns, importance)}
            
            # Save model
            model_dir = os.path.join(self.models_dir, symbol)
            os.makedirs(model_dir, exist_ok=True)
            
            with open(os.path.join(model_dir, 'model.pkl'), 'wb') as f:
                pickle.dump({
                    'model': best_model,
                    'scaler': scaler
                }, f)
            
            # Metadata
            metadata = {
                'model_type': self.model_type,
                'feature_columns': feature_columns,
                'target_column': self.target_column,
                'metrics': metrics,
                'feature_importance': feature_importance,
                'best_params': random_search.best_params_,
                'training_time': time.time() - start_time
            }
            
            with open(os.path.join(model_dir, 'metadata.json'), 'w') as f:
                json.dump(metadata, f, indent=4)
            
            logger.info(f"Completed {symbol} | R²: {metrics['r2']:.4f} | Time: {metadata['training_time']:.1f}s")
            return symbol, metadata
        except Exception as e:
            logger.error(f"Error training {symbol}: {str(e)}")
            return symbol, {'error': str(e)}

    def train(self, symbols, features=None, period='10y', interval='1d', 
              data_type='stock', vs_currency='USD', n_iter=15, cv=3, n_jobs_model=2):
        """
        Train models with parallel execution.
        
        Args:
            n_iter: RandomizedSearch iterations
            cv: Cross-validation folds
            n_jobs_model: Cores per model training
        """
        from src.data_collection.market_data import MarketDataCollector
        from src.analysis.technical import TechnicalAnalyzer
        
        if not isinstance(symbols, list):
            symbols = [symbols]
        
        # Collect all data first
        data_collector = MarketDataCollector()
        if data_type == 'crypto':
            data = data_collector.collect_crypto_data(
                symbols, vs_currency=vs_currency, period=period, interval=interval
            )
        else:
            data = data_collector.collect_historical_data(
                symbols, period=period, interval=interval
            )
        
        # Calculate indicators for all symbols
        for symbol, df in data.items():
            data[symbol] = TechnicalAnalyzer(df).calculate_indicators()
        
        # Determine parallel jobs
        total_cores = os.cpu_count() or 4
        max_parallel = max(1, total_cores // n_jobs_model)
        
        # Parallel training
        results = {}
        tasks = []
        for symbol in symbols:
            if symbol not in data:
                logger.warning(f"Skipping {symbol} - no data available")
                results[symbol] = {'error': 'No data'}
                continue
                
            tasks.append(delayed(self._train_single_symbol)(
                symbol, data[symbol], features, n_iter, cv, n_jobs_model
            ))
        
        # Execute parallel tasks
        if tasks:
            parallel_results = Parallel(n_jobs=max_parallel)(tasks)
            for symbol, res in parallel_results:
                results[symbol] = res
        
        return results

    def load(self, symbol):
        """
        Load the Gradient Boosting model for a given symbol.
        Args:
            symbol (str): Ticker symbol
        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        try:
            # Ensure model_type is set in __init__
            model_dir = os.path.join(self.models_dir, self.model_type, symbol)
            model_path = os.path.join(model_dir, 'model.pkl')
            metadata_path = os.path.join(model_dir, 'metadata.json')

            if not os.path.exists(model_path):
                logger.error(f"Model file not found: {model_path}")
                return False

            with open(model_path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']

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
        if self.model is None:
            logger.error("Model not loaded: self.model is None")
            return None
        if self.scaler is None:
            logger.error("Model not loaded: self.scaler is None")
            return None
        if not self.feature_columns:
            logger.error("Model not loaded: feature_columns is empty or None")
            return None

        try:
            # Ensure required features exist
            missing = [f for f in self.feature_columns if f not in df.columns]
            if missing:
                logger.error(f"Missing features: {missing}")
                return None
                
            X = df[self.feature_columns]
            if X.size == 0:
                logger.error("Empty feature matrix")
                return None

            X_scaled = self.scaler.transform(X)
            return self.model.predict(X_scaled)
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            return None

    def outputs_price_forecast(self) -> bool:
        return True

if __name__ == "__main__":
    gb_model = GradientBoostingModel()
    
    # Training configuration
    config = {
        'n_iter': 15,
        'cv': 3,
        'n_jobs_model': 2
    }
    
    # Train stocks
    stock_results = gb_model.train(
        symbols=['AAPL', 'MSFT', 'GOOG', 'AMZN', 'TSLA', 'META'],
        period='5y',  # Reduced for testing
        interval='1d',
        data_type='stock',
        **config
    )
    
    # Train crypto
    crypto_results = gb_model.train(
        symbols=['BTC', 'ETH'],
        period='5y',
        interval='1d',
        data_type='crypto',
        vs_currency='USD',
        **config
    )
    
    print("Training completed. Results saved.")