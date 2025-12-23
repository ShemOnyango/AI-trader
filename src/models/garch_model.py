"""GARCH model for volatility prediction."""
import os
import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path
from arch import arch_model
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Set up paths
root_dir = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.append(str(root_dir))

try:
    import config
    from src.utils.logger import get_logger
    from src.data_collection.market_data import MarketDataCollector
except ImportError as e:
    print(f"Error importing modules: {e}")
    config = {'ML': {'train_test_split': 0.8}}
    from ..utils.logger import get_logger

logger = get_logger(__name__)

class GARCHModel:
    """GARCH model for volatility prediction."""
    
    def __init__(self, models_dir=None):
        self.model_type = 'garch_model'
        self.model = None              # Will hold the ARCHModel object
        self.model_result = None       # Will hold the fitted model result
        self.p = 1
        self.q = 1
        self.data_type = 'stock'
        self.vs_currency = 'USD'
        self.feature_columns = ['returns']
        self.target_column = 'returns'
        self.metadata = {}
        
        # Set default model directory
        if models_dir is None or models_dir.endswith("models"):
            self.models_dir = os.path.join(root_dir, "models", self.model_type)
        else:
            self.models_dir = models_dir
            
        os.makedirs(self.models_dir, exist_ok=True)
    
    def _prepare_data(self, df, test_size=0.2):
        df = df.copy()
        df['returns'] = df['close'].pct_change() * 100  # Better scaling
        df = df.dropna()
        train_size = int(len(df) * (1 - test_size))
        train = df.iloc[:train_size]
        test = df.iloc[train_size:]
        return train['returns'].values, test['returns'].values
    
    def train(self, symbols, period='2y', interval='1d', data_type='stock', vs_currency='USD'):
        if not isinstance(symbols, list):
            symbols = [symbols]
        
        self.data_type = data_type
        self.vs_currency = vs_currency
        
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

        for symbol in symbols:
            if symbol not in data or data[symbol] is None:
                logger.error(f"No data for {symbol}")
                results[symbol] = {'error': 'No data'}
                continue
            
            df = data[symbol]
            logger.info(f"Training GARCH for {symbol}")
            
            try:
                train_returns, test_returns = self._prepare_data(df)

                # Create and fit model
                model = arch_model(train_returns, vol='Garch', p=self.p, q=self.q)
                model_result = model.fit(disp='off')

                forecast = model_result.forecast(horizon=1, reindex=False)
                predicted_var = forecast.variance.values[-1, :][0]
                actual_var = (test_returns ** 2).mean()

                mse = mean_squared_error([actual_var], [predicted_var])
                mae = mean_absolute_error([actual_var], [predicted_var])

                model_dir = os.path.join(self.models_dir, symbol)
                os.makedirs(model_dir, exist_ok=True)

                # Save the fitted model result
                with open(os.path.join(model_dir, 'model.pkl'), 'wb') as f:
                    pickle.dump(model_result, f)

                metadata = {
                    'model_type': self.model_type,
                    'feature_columns': self.feature_columns,
                    'target_column': self.target_column,
                    'metrics': {
                        'mse': float(mse),
                        'mae': float(mae)
                    },
                    'params': {
                        'p': self.p,
                        'q': self.q
                    },
                    'data_type': data_type,
                    'vs_currency': vs_currency if data_type == 'crypto' else None
                }

                with open(os.path.join(model_dir, 'metadata.json'), 'w') as f:
                    json.dump(metadata, f, indent=4)

                logger.info(f"Trained GARCH for {symbol} | MSE: {mse:.6f}")
                results[symbol] = metadata

            except Exception as e:
                logger.error(f"Error training {symbol}: {e}")
                results[symbol] = {'error': str(e)}

        return results

    def load(self, symbol):
        model_dir = os.path.join(self.models_dir, symbol)
        try:
            # Load fitted result
            model_path = os.path.join(model_dir, 'model.pkl')
            if not os.path.exists(model_path):
                logger.error(f"Model file not found: {model_path}")
                return False
                
            with open(model_path, 'rb') as f:
                self.model_result = pickle.load(f)

            # Load metadata
            metadata_path = os.path.join(model_dir, 'metadata.json')
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                    self.p = metadata['params']['p']
                    self.q = metadata['params']['q']
                    self.data_type = metadata.get('data_type', 'stock')
                    self.vs_currency = metadata.get('vs_currency', 'USD')
            
            logger.info(f"Successfully loaded model for {symbol}")
            return True
        except Exception as e:
            logger.error(f"Error loading {symbol}: {e}")
            return False

    def predict(self, df, horizon=1):
        """Return volatility predictions aligned with input DataFrame"""
        if not self.model_result:
            logger.error("Model not loaded or trained")
            return None
        
        try:
            # Initialize empty predictions array
            predictions = np.full(len(df), np.nan)
            
            # Only predict if we have enough data
            if len(df) < self.p + self.q + 1:
                # Only log this warning once per symbol
                logger.debug(f"Not enough data for GARCH prediction: {len(df)} < {self.p+self.q+1}")
                return predictions
                
            # Calculate returns
            df = df.copy()
            df['returns'] = df['close'].pct_change() * 100
            valid_mask = df['returns'].notna()
            
            # Predict only for valid points
            for i in range(len(df)):
                if i < max(self.p, self.q) or not valid_mask.iloc[i]:
                    continue
                    
                # Use expanding window of returns
                window = df['returns'].iloc[:i+1].dropna()
                
                # Forecast volatility
                forecast = self.model_result.forecast(
                    start=0,  # Use entire history
                    horizon=horizon,
                    reindex=False
                )
                predicted_var = forecast.variance.values[-1, :][0]
                predicted_vol = np.sqrt(predicted_var)
                
                # Store prediction as percentage
                predictions[i] = predicted_vol / 100
                
            return predictions
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return np.full(len(df), np.nan)
    
    def get_lookback_period(self):
        """Return minimum data required for prediction"""
        return self.p + self.q + 10  # 10 extra days buffer
    
    def outputs_price_forecast(self) -> bool:
        return False  # GARCH outputs volatility, not price forecast

if __name__ == "__main__":
    try:
        logger.info("Starting GARCH model testing...")
        
        gm = GARCHModel()
        
        # === Test on stock data ===
        stock_symbols = ['AAPL', 'MSFT', 'AMZN', 'GOOG', 'META', 'TSLA']
        stock_results = gm.train(
            symbols=stock_symbols,
            period='2y',
            interval='1d',
            data_type='stock'
        )
        print("\nStock Training Results:")
        print(json.dumps(stock_results, indent=4))
        
        for symbol in stock_symbols:
            test_gm = GARCHModel()
            if test_gm.load(symbol):
                data_collector = MarketDataCollector()
                df = data_collector.collect_historical_data(
                    [symbol], period='10y', interval='1d'
                )[symbol]
                prediction = test_gm.predict(df)
                if prediction is not None:
                    print(f"\n[{symbol}] Volatility prediction (last 5 values):")
                    print(prediction[-5:])
                else:
                    print(f"No prediction generated for {symbol}")
            else:
                print(f"Failed to load model for stock: {symbol}")
        
        # === Test on crypto data ===
        crypto_symbols = ['BTC', 'ETH']
        crypto_results = gm.train(
            symbols=crypto_symbols,
            period='10y',
            interval='1d',
            data_type='crypto',
            vs_currency='USD'
        )
        print("\nCrypto Training Results:")
        print(json.dumps(crypto_results, indent=4))
        
        for symbol in crypto_symbols:
            test_gm = GARCHModel()
            if test_gm.load(symbol):
                data_collector = MarketDataCollector()
                df = data_collector.collect_crypto_data(
                    [symbol], vs_currency='USD', period='10y', interval='1d'
                )[symbol]
                prediction = test_gm.predict(df)
                if prediction is not None:
                    print(f"\n[{symbol}] Volatility prediction (last 5 values):")
                    print(prediction[-5:])
                else:
                    print(f"No prediction generated for {symbol}")
            else:
                print(f"Failed to load model for crypto: {symbol}")
        
        logger.info("GARCH model testing completed.")
        
    except Exception as e:
        logger.error(f"Error during main execution: {e}")