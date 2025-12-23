"""
Machine learning based trading strategy.

This module implements a trading strategy based on machine learning predictions.
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent.parent

from .base_strategy import BaseStrategy
from ..models.model_factory import ModelFactory
from ..analysis.technical import TechnicalAnalyzer
from ..utils.logger import get_logger

logger = get_logger(__name__)

# Standard features all models should expect
DEFAULT_FEATURES = [
    'close', 'volume', 'sma_20', 'sma_50', 'rsi_14', 
    'macd', 'bb_middle', 'bb_upper', 'bb_lower', 'atr_14',
    'adx_14', 'vwap', 'return', 'volatility_21'
]

class MLStrategy(BaseStrategy):
    """Trading strategy based on machine learning predictions."""

    def __init__(self, model_type='linear', threshold=0.01, stop_loss=0.02, take_profit=0.04,
                 sentiment_threshold=0.3, sentiment_weight=0.25, **kwargs):
        """
        Initialize the MLStrategy.

        Args:
            model_type (str): Type of ML model to use
            threshold (float): Threshold for taking action based on predicted return
            stop_loss (float): Stop loss percentage
            take_profit (float): Take profit percentage
            **kwargs: Additional keyword arguments
        """
        name = kwargs.pop('name', f"ML_{model_type.capitalize()}")
        super().__init__(name=name)
        self.model_type = model_type
        self.threshold = threshold
        self.stop_loss_pct = stop_loss
        self.take_profit_pct = take_profit
        self.models = {}  # Dict to store models for each symbol
        self.logger = get_logger(__name__)

        # Create model factory
        self.model_factory = ModelFactory()
        self.sentiment_threshold = sentiment_threshold
        self.sentiment_weight = sentiment_weight

    def _load_model(self, symbol):
        """Load the ML model for a symbol."""
        if symbol in self.models:
            model_obj = self.models[symbol]
            if hasattr(model_obj, 'predict'):
                return True
            else:
                self.logger.warning(f"Existing model for {symbol} is invalid. Reloading.")
                del self.models[symbol]

        try:
            # Create model instance
            model_instance = self.model_factory.create_model(self.model_type)
            
            # Try standard load method first
            if model_instance.load(symbol):
                # Ensure model has feature columns
                if not hasattr(model_instance, 'feature_columns') or not model_instance.feature_columns:
                    logger.warning(f"Model for {symbol} missing feature columns. Using defaults.")
                    model_instance.feature_columns = DEFAULT_FEATURES
                
                self.models[symbol] = model_instance
                return True
            
            # Fallback to path-based loading
            model_dir = os.path.join(root_dir, "models", self.model_type, symbol)
            model_path = os.path.join(model_dir, "model.pkl")
            metadata_path = os.path.join(model_dir, "metadata.json")
            
            if os.path.exists(model_path):
                try:
                    # Unified loading approach
                    if hasattr(model_instance, "load_from_paths"):
                        success = model_instance.load_from_paths(
                            model_path=model_path,
                            metadata_path=metadata_path
                        )
                    else:
                        # Fallback: let the model handle path building internally
                        success = model_instance.load(symbol)
                    
                    if success:
                        # Ensure model has feature columns
                        if not hasattr(model_instance, 'feature_columns') or not model_instance.feature_columns:
                            logger.warning(f"Model for {symbol} missing feature columns. Using defaults.")
                            model_instance.feature_columns = DEFAULT_FEATURES
                        
                        self.models[symbol] = model_instance
                        return True
                except Exception as e:
                    logger.error(f"Error loading model from paths for {symbol}: {e}")
            
            self.logger.error(f"Model loading failed for {symbol}")
            return False

        except Exception as e:
            self.logger.error(f"Critical error loading model for {symbol}: {e}")
            return False

    def generate_signals(self, data, sentiment_data=None):
        """
        Generate trading signals based on ML predictions and optional sentiment data.

        Args:
            data (dict): Dictionary mapping symbols to DataFrames with market data.
            sentiment_data (dict): Optional dictionary mapping symbols to sentiment scores or DataFrames.

        Returns:
            dict: Dictionary mapping symbols to DataFrames with signals and predicted returns.
        """
        signals = {}

        for symbol, df in data.items():
            if df is None or df.empty:
                self.logger.warning(f"No data available for {symbol}")
                signals[symbol] = pd.DataFrame()
                continue

            if not self._load_model(symbol):
                signals[symbol] = pd.DataFrame()
                continue

            try:
                tech_analyzer = TechnicalAnalyzer(df)
                df_with_indicators = tech_analyzer.calculate_indicators()

                if df_with_indicators is None or df_with_indicators.empty:
                    self.logger.error(f"Indicator generation failed for {symbol}")
                    signals[symbol] = pd.DataFrame()
                    continue

                # Get model and required features
                model_obj = self.models.get(symbol)
                required_features = getattr(model_obj, 'feature_columns', DEFAULT_FEATURES)
                
                # Handle missing features
                missing_features = [f for f in required_features if f not in df_with_indicators.columns]
                if missing_features:
                    self.logger.warning(f"Filling missing features for {symbol}: {missing_features}")
                    for feature in missing_features:
                        df_with_indicators[feature] = 0.0
                
                # Prepare data for prediction
                df_clean = df_with_indicators[required_features].dropna()
                if df_clean.empty:
                    self.logger.warning(f"No valid data after cleaning for {symbol}")
                    signals[symbol] = pd.DataFrame()
                    continue

                # Predict
                try:
                    predictions = model_obj.predict(df_clean)
                    if predictions is None or len(predictions) == 0:
                        self.logger.warning(f"No predictions generated for {symbol}")
                        signals[symbol] = pd.DataFrame()
                        continue
                except Exception as e:
                    self.logger.error(f"Model prediction failed for {symbol}: {e}")
                    signals[symbol] = pd.DataFrame()
                    continue

                # Align predictions with DataFrame
                if len(predictions) != len(df_clean):
                    self.logger.warning(
                        f"Prediction count mismatch for {symbol}: "
                        f"Expected {len(df_clean)}, got {len(predictions)}. Using last prediction."
                    )
                    # Use last prediction for all rows
                    aligned_predictions = np.full(len(df_clean), predictions[-1])
                else:
                    aligned_predictions = predictions

                # Build signal DataFrame
                signal_df = pd.DataFrame(index=df_clean.index)
                signal_df['symbol'] = symbol
                signal_df['close'] = df_with_indicators['close'].reindex(signal_df.index)
                
                # Flatten predictions
                predicted_values = aligned_predictions.flatten()
                
                # Calculate predicted returns
                if model_obj.outputs_price_forecast():
                    predicted_returns = (predicted_values - signal_df['close']) / signal_df['close']
                else:
                    predicted_returns = predicted_values
                
                signal_df['predicted_value'] = predicted_values
                signal_df['predicted_return'] = predicted_returns

                # Generate signals based on threshold
                base_signals = np.where(
                    predicted_returns > self.threshold, 'buy',
                    np.where(predicted_returns < -self.threshold, 'sell', 'hold')
                )
                signal_df['signal'] = base_signals
                signal_df['base_signal'] = base_signals

                # Add SL/TP for buy signals
                buy_mask = signal_df['signal'] == 'buy'
                signal_df['stop_loss'] = np.where(
                    buy_mask, 
                    signal_df['close'] * (1 - self.stop_loss_pct), 
                    np.nan
                )
                signal_df['take_profit'] = np.where(
                    buy_mask, 
                    signal_df['close'] * (1 + self.take_profit_pct), 
                    np.nan
                )

                # Apply sentiment adjustment to the most recent signal only
                if sentiment_data and symbol in sentiment_data:
                    sentiment_info = sentiment_data[symbol]
                    if isinstance(sentiment_info, pd.DataFrame) and not sentiment_info.empty:
                        # Get latest sentiment score
                        latest_sentiment = sentiment_info.iloc[-1].get('sentiment_score', 0)
                        
                        # Adjust only the most recent signal
                        if not signal_df.empty:
                            last_idx = signal_df.index[-1]
                            original_signal = signal_df.loc[last_idx, 'signal']
                            adjusted_signal = self._adjust_signal_with_sentiment(
                                original_signal, 
                                latest_sentiment
                            )
                            signal_df.loc[last_idx, 'signal'] = adjusted_signal

                signals[symbol] = signal_df
                self.logger.debug(f"Generated signals for {symbol} with shape {signal_df.shape}")

            except Exception as e:
                self.logger.error(f"Error generating signals for {symbol}: {e}")
                signals[symbol] = pd.DataFrame()

        return signals

    def _adjust_signal_with_sentiment(self, tech_signal, sentiment_score):
        """
        Adjust signal based on sentiment.

        Args:
            tech_signal (str): Initial signal ('buy', 'sell', 'hold')
            sentiment_score (float): Sentiment score for the symbol

        Returns:
            str: Adjusted signal
        """
        # Convert to lowercase for consistent comparison
        tech_signal = tech_signal.lower()
        
        # Enhance bullish signals with positive sentiment
        if sentiment_score > self.sentiment_threshold:
            if tech_signal in ['buy', 'hold']:
                return 'strong_buy'
        
        # Diminish signals with negative sentiment
        elif sentiment_score < -self.sentiment_threshold:
            if tech_signal in ['buy', 'strong_buy']:
                return 'hold' if abs(sentiment_score) < 0.5 else 'sell'
        
        return tech_signal

    def train_models(self, symbols, period='10y', interval='1d'):
        """
        Train ML models for the specified symbols.

        Args:
            symbols (list): List of ticker symbols
            period (str): Period to train on (e.g., '2y', '5y')
            interval (str): Data interval (e.g., '1d', '1h')

        Returns:
            dict: Training results
        """
        if not isinstance(symbols, list):
            symbols = [symbols]

        results = {}
        for symbol in symbols:
            # Create a new model instance for each symbol
            model_instance = self.model_factory.create_model(self.model_type)
            self.logger.info(f"Training {self.model_type} model for {symbol}...")

            # Train model
            try:
                symbol_train_result = model_instance.train(
                    [symbol], 
                    period=period, 
                    interval=interval
                )
                
                # Handle results
                if symbol in symbol_train_result and 'error' not in symbol_train_result[symbol]:
                    results[symbol] = symbol_train_result[symbol]
                    
                    # Load trained model into strategy
                    if model_instance.load(symbol):
                        self.models[symbol] = model_instance
                        self.logger.info(f"Successfully loaded trained model for {symbol}")
                    else:
                        self.logger.error(f"Failed to load trained model for {symbol}")
                else:
                    error_msg = symbol_train_result.get(symbol, {}).get('error', 'Unknown error')
                    self.logger.error(f"Training failed for {symbol}: {error_msg}")
                    results[symbol] = {'error': error_msg}
                    
            except Exception as e:
                error_msg = f"Training exception for {symbol}: {str(e)}"
                self.logger.error(error_msg)
                results[symbol] = {'error': error_msg}

        return results
    
    def get_required_lookback(self, symbols=None):
        """Get maximum lookback period required by any model (at least 100 days)."""
        max_lookback = 100  # Default minimum
        
        # Get lookback from loaded models
        for symbol, model in self.models.items():
            if hasattr(model, 'get_lookback_period'):
                model_lookback = model.get_lookback_period()
            elif hasattr(model, 'feature_columns') and model.feature_columns:
                model_lookback = 0
                for feat in model.feature_columns:
                    digits = [int(s) for s in feat.split('_') if s.isdigit()]
                    if digits:
                        model_lookback = max(model_lookback, max(digits))
            else:
                model_lookback = 100
                
            if model_lookback > max_lookback:
                max_lookback = model_lookback
                
        return max_lookback

def main():
    import pandas as pd
    import numpy as np
    from datetime import datetime

    # Initialize ML strategy
    strategy = MLStrategy(model_type='linear', threshold=0.01)

    # Symbols to test
    symbols = ['AAPL', 'MSFT']
    print("Training models...")

    # Train model on historical data
    train_results = strategy.train_models(symbols, period='2y', interval='1d')
    print("Training complete:", train_results)

    # Simulate realistic historical data
    data = {}
    for symbol in symbols:
        dates = pd.date_range(end=datetime.today(), periods=100)
        prices = np.cumprod(1 + np.random.normal(0.001, 0.02, 100))
        df = pd.DataFrame({
            'open': prices * 0.99,
            'high': prices * 1.01,
            'low': prices * 0.98,
            'close': prices,
            'volume': np.random.randint(1000000, 5000000, size=100)
        }, index=dates)
        data[symbol] = df

    # Generate trading signals
    print("\nGenerating signals...")
    signals = strategy.generate_signals(data)

    for symbol, signal_df in signals.items():
        if not signal_df.empty:
            print(f"\nSignals for {symbol} (last 5):")
            print(signal_df.tail())
        else:
            print(f"\nNo signals generated for {symbol}")

if __name__ == "__main__":
    main()