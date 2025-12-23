"""Prophet model for stock price prediction."""
import os
import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path
from prophet import Prophet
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
    config = {'ML': {'train_test_split': 0.8}}
    from ..utils.logger import get_logger

logger = get_logger(__name__)

class ProphetModel:
    """Facebook's Prophet model for stock price prediction."""
    
    def __init__(self, models_dir=None):
        if models_dir is None:
            self.models_dir = os.path.join(root_dir, "models", "prophet")
        else:
            self.models_dir = models_dir
            
        self.model = None
        self.data_type = 'stock'
        self.vs_currency = 'USD'
        self.model_type = 'prophet'
        self.metadata = {}
        os.makedirs(self.models_dir, exist_ok=True)
    
    def get_lookback_period(self):
        """Get required lookback period (0 for Prophet)"""
        return 0
    
    def _prepare_data(self, df, test_size=0.2):
        # Create a clean copy of the DataFrame
        df = df.copy()
        
        # Reset index and ensure we have a datetime column
        if not isinstance(df.index, pd.DatetimeIndex):
            # Try to find a datetime column
            datetime_cols = ['date', 'timestamp', 'time', 'datetime']
            for col in datetime_cols:
                if col in df.columns:
                    df = df.set_index(col)
                    break
            
            if not isinstance(df.index, pd.DatetimeIndex):
                logger.error("No datetime index found in DataFrame")
                return None, None
        
        # Create the required dataframe for Prophet
        prophet_df = pd.DataFrame({
            'ds': df.index,
            'y': df['close']
        })
        
        # Handle timezone information
        if prophet_df['ds'].dt.tz is not None:
            prophet_df['ds'] = prophet_df['ds'].dt.tz_localize(None)
        
        # Drop NaN values
        prophet_df = prophet_df.dropna(subset=['y'])
        
        # Split data
        train_size = int(len(prophet_df) * (1 - test_size))
        train = prophet_df.iloc[:train_size]
        test = prophet_df.iloc[train_size:]
        
        return train, test
    
    def train(self, symbols, period='10y', interval='1d', data_type='stock', vs_currency='USD'):
        if not isinstance(symbols, list):
            symbols = [symbols]
        
        # Store asset type
        self.data_type = data_type
        self.vs_currency = vs_currency
        
        # Get data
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
            if symbol not in data:
                logger.error(f"No data for {symbol}")
                results[symbol] = {'error': 'No data'}
                continue
                
            df = data[symbol]
            logger.info(f"Training Prophet for {symbol}")
            try:
                # Ensure data is sorted by date
                df = df.sort_index(ascending=True)
                
                # Prepare data
                train, test = self._prepare_data(df)
                
                # Validate data after preparation
                if train is None or test is None:
                    raise ValueError("Data preparation failed")
                if len(train) == 0 or len(test) == 0:
                    raise ValueError("No valid data after preparation")
                
                # Train model
                self.model = Prophet(
                    daily_seasonality=False,
                    weekly_seasonality=True,
                    yearly_seasonality=True
                )
                self.model.fit(train)
                
                # Create future dataframe for test period
                future = self.model.make_future_dataframe(periods=len(test))
                
                # Forecast
                forecast = self.model.predict(future)
                forecast = forecast[['ds', 'yhat']].merge(test, on='ds', how='right')
                
                # Drop NaN values before evaluation
                forecast = forecast.dropna(subset=['y', 'yhat'])
                
                # Evaluate
                y_true = forecast['y'].values
                y_pred = forecast['yhat'].values
                
                if len(y_true) == 0 or len(y_pred) == 0:
                    raise ValueError("No valid data for evaluation after dropping NaNs")
                
                mse = mean_squared_error(y_true, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_true, y_pred)
                r2 = r2_score(y_true, y_pred)
                
                # Save model
                model_dir = os.path.join(self.models_dir, symbol)
                os.makedirs(model_dir, exist_ok=True)
                
                with open(os.path.join(model_dir, 'model.pkl'), 'wb') as f:
                    pickle.dump(self.model, f)
                    
                metadata = {
                    'model_type': 'prophet',
                    'feature_columns': [],  # Prophet uses only 'ds' and 'y'
                    'target_column': 'y',
                    'metrics': {
                        'mse': float(mse),
                        'rmse': float(rmse),
                        'mae': float(mae),
                        'r2': float(r2)
                    },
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
        model_dir = os.path.join(self.models_dir, symbol)
        
        try:
            # Load metadata
            with open(os.path.join(model_dir, 'metadata.json'), 'r') as f:
                metadata = json.load(f)
                self.metadata = metadata
                self.data_type = metadata.get('data_type', 'stock')
                self.vs_currency = metadata.get('vs_currency', 'USD')
            
            # Load model
            with open(os.path.join(model_dir, 'model.pkl'), 'rb') as f:
                self.model = pickle.load(f)
                
            logger.info(f"Loaded Prophet model for {symbol}")
            return True
        except Exception as e:
            logger.error(f"Error loading {symbol}: {e}")
            return False

    def load_from_paths(self, model_path, metadata_path, scaler_path=None):
        """
        Alternative loading method for MLStrategy compatibility.
        
        Args:
            model_path (str): Path to model file
            metadata_path (str): Path to metadata file
            scaler_path (str): Not used for Prophet (for compatibility only)
            
        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        try:
            # Load model
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
                
            # Load metadata
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self.metadata = metadata
                self.data_type = metadata.get('data_type', 'stock')
                self.vs_currency = metadata.get('vs_currency', 'USD')
                
            logger.info(f"Prophet model loaded successfully from paths")
            return True
        except Exception as e:
            logger.error(f"Load from paths failed: {e}")
            return False
    
    def predict(self, df):
        """
        Predict future values based on the given dataframe's index.
        Expects df to have a datetime index (as in generate_signals).
        """
        if not self.model:
            logger.error("Model not loaded")
            return None

        try:
            # Extract dates from the DataFrame's index
            if not isinstance(df.index, pd.DatetimeIndex):
                # Try to convert to datetime if possible
                try:
                    df.index = pd.to_datetime(df.index)
                except:
                    raise ValueError("Input dataframe must have a DatetimeIndex or convertible index")
            
            # Create prediction dataframe
            future_dates = pd.DataFrame({'ds': df.index})
            
            # Remove timezone from datetime if present
            if future_dates['ds'].dt.tz is not None:
                future_dates['ds'] = future_dates['ds'].dt.tz_localize(None)
            
            # Predict for those future dates
            forecast = self.model.predict(future_dates)
            return forecast['yhat'].values  # return as numpy array

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return None

    def outputs_price_forecast(self) -> bool:
        return True

if __name__ == "__main__":
    try:
        prophet_model = ProphetModel()

        # Combine stock and crypto symbols
        stock_symbols = ['AAPL', 'MSFT', 'AMZN', 'GOOG', 'META', 'TSLA']
        crypto_symbols = ['BTC', 'ETH']

        # --- Train and test on stock data ---
        stock_results = prophet_model.train(
            symbols=stock_symbols,
            period='5y',  # Shorter for faster testing
            interval='1d',
            data_type='stock'
        )

        print("Stock training results:")
        print(json.dumps(stock_results, indent=4))

        for symbol in stock_symbols:
            if prophet_model.load(symbol):
                print(f"{symbol} model loaded successfully.")
                # Create future dates DataFrame for prediction
                last_date = prophet_model.model.history['ds'].max()
                future_dates = pd.date_range(
                    start=last_date + pd.Timedelta(days=1),
                    periods=30,
                    freq='D'
                )
                future_df = pd.DataFrame(index=future_dates)
                forecast = prophet_model.predict(future_df)
                print(f"{symbol} forecast (last 5 days):")
                print(pd.Series(forecast, index=future_dates).tail())
            else:
                print(f"Failed to load model for {symbol}")

        # --- Train and test on crypto data (BTC) ---
        crypto_results = prophet_model.train(
            symbols=crypto_symbols,
            period='5y',  # Shorter for faster testing
            interval='1d',
            data_type='crypto',
            vs_currency='USD'
        )

        print("Crypto training results:")
        print(json.dumps(crypto_results, indent=4))

        for symbol in crypto_symbols:
            if prophet_model.load(symbol):
                print(f"{symbol} model loaded successfully.")
                # Create future dates DataFrame for prediction
                last_date = prophet_model.model.history['ds'].max()
                future_dates = pd.date_range(
                    start=last_date + pd.Timedelta(days=1),
                    periods=30,
                    freq='D'
                )
                future_df = pd.DataFrame(index=future_dates)
                forecast = prophet_model.predict(future_df)
                print(f"{symbol} forecast (last 5 days):")
                print(pd.Series(forecast, index=future_dates).tail())
            else:
                print(f"Failed to load model for {symbol}")

    except Exception as e:
        print(f"Error in main: {e}")