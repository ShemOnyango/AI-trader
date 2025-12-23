"""Machine Learning Ensemble Strategy."""

import numpy as np
import pandas as pd
import os
from .ml_strategy import MLStrategy
from ..models.model_factory import ModelFactory
from ..utils.logger import get_logger
from ..analysis.technical import TechnicalAnalyzer

logger = get_logger(__name__)

# Standard features all models should expect
DEFAULT_FEATURES = [
    'close', 'volume', 'sma_20', 'sma_50', 'rsi_14', 
    'macd', 'bb_middle', 'bb_upper', 'bb_lower', 'atr_14',
    'adx_14', 'vwap', 'return', 'volatility_21'
]

class MLEnsembleStrategy(MLStrategy):
    """Trading strategy based on ensemble of ML models."""

    def __init__(self, model_types=['linear', 'xgboost', 'random_forest'], threshold=0.01, 
                 stop_loss=0.02, take_profit=0.04, sentiment_threshold=0.3, 
                 sentiment_weight=0.25, **kwargs):
        """
        Initialize the ML Ensemble Strategy.
        
        Args:
            model_types (list): List of ML model types to use
            threshold (float): Threshold for taking action
            stop_loss (float): Stop loss percentage
            take_profit (float): Take profit percentage
            **kwargs: Additional keyword arguments
        """
        name = kwargs.pop('name', f"ML_Ensemble_{'_'.join(model_types)}")
        super().__init__(name=name, model_type='ensemble', **kwargs)
        self.model_types = model_types
        self.threshold = threshold
        self.stop_loss_pct = stop_loss
        self.take_profit_pct = take_profit
        self.ensemble_models = {}
        self.model_factory = ModelFactory()
        self.sentiment_threshold = sentiment_threshold
        self.sentiment_weight = sentiment_weight

    def _load_model(self, symbol):
        """Load all models in the ensemble for a symbol."""
        if symbol in self.ensemble_models:
            return True  # Already loaded

        try:
            self.ensemble_models[symbol] = {}
            
            for model_type in self.model_types:
                model = self.model_factory.create_model(model_type)
                
                # Load model using standard method
                if model.load(symbol):
                    # Ensure feature columns exist
                    if not hasattr(model, 'feature_columns') or not model.feature_columns:
                        logger.warning(f"{model_type} model missing feature columns. Using defaults.")
                        model.feature_columns = DEFAULT_FEATURES
                    
                    self.ensemble_models[symbol][model_type] = model
                    logger.info(f"Loaded {model_type} model for {symbol}")
                else:
                    logger.error(f"Failed to load {model_type} model for {symbol}")
            
            # Check if any models loaded successfully
            if not self.ensemble_models[symbol]:
                logger.error(f"No models loaded for {symbol}")
                return False
                
            return True
        except Exception as e:
            logger.error(f"Error loading models for {symbol}: {e}")
            return False

    def generate_signals(self, data, sentiment_data=None):
        """Generate signals using ensemble prediction."""
        signals = {}

        for symbol, df in data.items():
            if df is None or df.empty:
                logger.warning(f"No data available for {symbol}")
                signals[symbol] = pd.DataFrame()
                continue

            if not self._load_model(symbol):
                signals[symbol] = pd.DataFrame()
                continue

            try:
                # Prepare data with indicators
                tech_analyzer = TechnicalAnalyzer(df)
                df_ind = tech_analyzer.calculate_indicators()
                
                if df_ind is None or df_ind.empty:
                    logger.error(f"Indicator generation failed for {symbol}")
                    signals[symbol] = pd.DataFrame()
                    continue
                    
                # Create signal DataFrame
                signal_df = pd.DataFrame(index=[df_ind.index[-1]])
                signal_df['symbol'] = symbol
                signal_df['close'] = df_ind['close'].iloc[-1]
                
                # Collect predictions from all models
                predictions = []
                weights = []
                
                for model_type, model in self.ensemble_models[symbol].items():
                    try:
                        # Get model-specific features
                        required_features = model.feature_columns
                        
                        # Handle missing features
                        missing = [f for f in required_features if f not in df_ind.columns]
                        if missing:
                            logger.warning(f"Missing features for {model_type}: {missing}. Filling with 0.")
                            for feature in missing:
                                df_ind[feature] = 0.0
                            
                        # Prepare input data (last row only)
                        model_input = df_ind[required_features].iloc[[-1]]
                        
                        # Make prediction
                        pred = model.predict(model_input)
                        if pred is not None and len(pred) > 0:
                            predictions.append(pred[0])
                            
                            # Use model performance as weight
                            weight = model.metadata.get('metrics', {}).get('r2', 0.5)
                            weights.append(max(weight, 0.1))  # Minimum weight 0.1
                    except Exception as e:
                        logger.error(f"Prediction failed for {model_type} on {symbol}: {e}")
                
                if not predictions:
                    logger.warning(f"No predictions for {symbol}")
                    signals[symbol] = pd.DataFrame()
                    continue
                    
                # Calculate weighted average prediction
                if weights and sum(weights) > 0:
                    avg_prediction = np.average(predictions, weights=weights)
                else:
                    avg_prediction = np.mean(predictions)
                
                # Calculate predicted return
                predicted_return = (avg_prediction - signal_df['close'].iloc[0]) / signal_df['close'].iloc[0]
                
                # Generate base signal
                base_signal = 'hold'
                if predicted_return > self.threshold:
                    base_signal = 'buy'
                elif predicted_return < -self.threshold:
                    base_signal = 'sell'
                
                signal_df['predicted_value'] = avg_prediction
                signal_df['predicted_return'] = predicted_return
                signal_df['base_signal'] = base_signal
                signal_df['signal'] = base_signal  # Will be adjusted by sentiment
                
                # Add SL/TP
                if base_signal == 'buy':
                    signal_df['stop_loss'] = signal_df['close'] * (1 - self.stop_loss_pct)
                    signal_df['take_profit'] = signal_df['close'] * (1 + self.take_profit_pct)
                else:
                    signal_df['stop_loss'] = np.nan
                    signal_df['take_profit'] = np.nan
                
                # Apply sentiment adjustment
                if sentiment_data and symbol in sentiment_data:
                    sentiment_df = sentiment_data[symbol]
                    if not sentiment_df.empty:
                        latest_sentiment = sentiment_df.iloc[-1].get('sentiment_score', 0)
                        signal_df['sentiment_score'] = latest_sentiment
                        signal_df['signal'] = self._adjust_signal_with_sentiment(
                            base_signal, 
                            latest_sentiment
                        )
                
                signals[symbol] = signal_df
                
            except Exception as e:
                logger.error(f"Error generating signal for {symbol}: {e}")
                signals[symbol] = pd.DataFrame()

        return signals

    def train_models(self, symbols, period='10y', interval='1d'):
        """Train all models in the ensemble for each symbol."""
        results = {}
        
        for model_type in self.model_types:
            model = self.model_factory.create_model(model_type)
            model_results = model.train(symbols, period=period, interval=interval)
            results[model_type] = model_results
            
            # Store trained models in ensemble
            for symbol in symbols:
                if symbol in model_results and 'error' not in model_results[symbol]:
                    if symbol not in self.ensemble_models:
                        self.ensemble_models[symbol] = {}
                    self.ensemble_models[symbol][model_type] = model
        
        return results

    def get_required_lookback(self):
        """Get maximum lookback period required by any model in ensemble."""
        max_lookback = 0
        
        for symbol_models in self.ensemble_models.values():
            for model in symbol_models.values():
                # Check if model has lookback attribute
                if hasattr(model, 'lookback_period'):
                    model_lookback = model.lookback_period
                # Estimate from feature names
                elif hasattr(model, 'feature_columns') and model.feature_columns:
                    model_lookback = 0
                    for feat in model.feature_columns:
                        digits = [int(s) for s in feat.split('_') if s.isdigit()]
                        if digits:
                            model_lookback = max(model_lookback, max(digits))
                else:
                    model_lookback = 100  # Default
                
                if model_lookback > max_lookback:
                    max_lookback = model_lookback
        
        return max(max_lookback, 100)  # Minimum 100 periods