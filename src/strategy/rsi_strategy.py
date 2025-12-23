"""Relative Strength Index (RSI) Strategy."""

import pandas as pd
import numpy as np
from .base_strategy import BaseStrategy
from ..analysis.technical import TechnicalAnalyzer
from ..utils.logger import get_logger
from ta.momentum import RSIIndicator  # Add this import

logger = get_logger(__name__)

class RSIStrategy(BaseStrategy):
    """RSI based trading strategy."""
    
    def __init__(self, rsi_period=14, oversold=30, overbought=70, **kwargs):
        """
        Initialize the RSI Strategy.
        
        Args:
            rsi_period (int): Period for RSI calculation
            oversold (float): Oversold threshold
            overbought (float): Overbought threshold
            **kwargs: Additional keyword arguments
        """
        name = kwargs.pop('name', f"RSI_{rsi_period}_{oversold}_{overbought}")
        super().__init__(name=name)
        self.rsi_period = rsi_period
        self.oversold = oversold
        self.overbought = overbought
        self.positions = {}  # Track positions for each symbol
    
    def get_required_lookback(self):
        """Get required lookback period for RSI calculation"""
        return max(self.rsi_period * 2, 100)  # Minimum 100 periods
    
    def generate_signals(self, data, sentiment_data=None):
        """
        Generate trading signals based on RSI.
        
        Args:
            data (dict): Dictionary mapping symbols to DataFrames with market data
            sentiment_data (dict): Optional sentiment data (for interface consistency)
            
        Returns:
            dict: Dictionary mapping symbols to DataFrames with signals
        """
        signals = {}
        
        for symbol, df in data.items():
            if df is None or df.empty:
                logger.warning(f"No data available for {symbol}")
                signals[symbol] = pd.DataFrame()
                continue
            
            try:
                # FIX: Calculate RSI directly instead of using TechnicalAnalyzer method
                if 'close' not in df.columns:
                    logger.error(f"Missing 'close' column for {symbol}")
                    signals[symbol] = pd.DataFrame()
                    continue
                
                # Calculate RSI using ta library directly
                rsi_indicator = RSIIndicator(close=df['close'], window=self.rsi_period)
                rsi_values = rsi_indicator.rsi()
                
                # Create signals DataFrame
                signal_df = pd.DataFrame(index=df.index)
                signal_df['symbol'] = symbol
                signal_df['close'] = df['close']
                signal_df['rsi'] = rsi_values
                
                # Generate signals
                signal_df['base_signal'] = np.select(
                    [
                        signal_df['rsi'] < self.oversold,
                        signal_df['rsi'] > self.overbought
                    ],
                    ['buy', 'sell'],
                    default='hold'
                )
                
                # Add signal strength based on RSI position
                signal_df['strength'] = np.where(
                    signal_df['rsi'] < self.oversold,
                    (self.oversold - signal_df['rsi']) / self.oversold,
                    np.where(
                        signal_df['rsi'] > self.overbought,
                        (signal_df['rsi'] - self.overbought) / (100 - self.overbought),
                        0
                    )
                )
                
                # Final signal (can be modified by sentiment if added later)
                signal_df['signal'] = signal_df['base_signal']
                
                # Add stop loss/take profit for buy signals
                buy_mask = signal_df['signal'] == 'buy'
                signal_df['stop_loss'] = np.where(
                    buy_mask, 
                    signal_df['close'] * (1 - 0.02),  # 2% stop loss
                    np.nan
                )
                signal_df['take_profit'] = np.where(
                    buy_mask, 
                    signal_df['close'] * (1 + 0.04),  # 4% take profit
                    np.nan
                )
                
                signals[symbol] = signal_df
                logger.info(f"Generated RSI signals for {symbol}")
            
            except Exception as e:
                logger.error(f"Error generating signals for {symbol}: {e}")
                signals[symbol] = pd.DataFrame()
        
        return signals

    def calculate_position_size(self, signal, current_price, account_balance, risk_per_trade=0.02):
        """Calculate position size based on account balance and risk parameters"""
        if signal['signal'] == 'buy':
            # Simple position sizing: 5% of account balance per trade
            return (account_balance * 0.05) / current_price
        return 0