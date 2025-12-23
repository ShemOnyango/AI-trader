"""Moving Average Crossover Strategy."""

import pandas as pd
import numpy as np
from .base_strategy import BaseStrategy
from ..analysis.technical import TechnicalAnalyzer
from ..utils.logger import get_logger

logger = get_logger(__name__)


class MACrossoverStrategy(BaseStrategy):
    """Moving average crossover trading strategy."""
    
    def __init__(self, short_window=20, long_window=50, **kwargs):
        """
        Initialize the MA Crossover Strategy.
        
        Args:
            short_window (int): Short moving average window
            long_window (int): Long moving average window
            **kwargs: Additional keyword arguments
        """
        super().__init__(name=f"MA_Crossover_{short_window}_{long_window}")
        self.short_window = short_window
        self.long_window = long_window
        self.positions = {}  # Track positions for each symbol
    
    def get_required_lookback(self):
        """Get required lookback period for MA calculation"""
        return max(self.short_window, self.long_window) * 3  # Minimum 3x the longest MA
    
    def calculate_position_size(self, signal, current_price, account_balance, risk_per_trade=0.02):
        """Calculate position size based on account balance"""
        if signal['signal'] == 'buy':
            # Simple position sizing: 5% of account balance per trade
            return (account_balance * 0.05) / current_price
        return 0
    
    def generate_signals(self, data, sentiment_data=None):
        """
        Generate trading signals based on MA crossover.
        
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
                # Ensure we have close prices
                if 'close' not in df.columns:
                    logger.error(f"Missing 'close' column for {symbol}")
                    signals[symbol] = pd.DataFrame()
                    continue
                
                # Calculate moving averages
                df = df.copy()  # Avoid modifying original data
                df['short_ma'] = df['close'].rolling(self.short_window).mean()
                df['long_ma'] = df['close'].rolling(self.long_window).mean()
                
                # Create signals DataFrame
                signal_df = pd.DataFrame(index=df.index)
                signal_df['symbol'] = symbol
                signal_df['close'] = df['close']
                signal_df['short_ma'] = df['short_ma']
                signal_df['long_ma'] = df['long_ma']
                
                # Generate signals with crossover detection
                signal_df['signal'] = 'hold'
                signal_df['crossover_up'] = (df['short_ma'] > df['long_ma']) & (df['short_ma'].shift(1) <= df['long_ma'].shift(1))
                signal_df['crossover_down'] = (df['short_ma'] < df['long_ma']) & (df['short_ma'].shift(1) >= df['long_ma'].shift(1))
                
                signal_df.loc[signal_df['crossover_up'], 'signal'] = 'buy'
                signal_df.loc[signal_df['crossover_down'], 'signal'] = 'sell'
                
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
                
                # Include crossover flags in output
                signal_df['crossover_up'] = signal_df['crossover_up'].astype(bool)
                signal_df['crossover_down'] = signal_df['crossover_down'].astype(bool)
                
                signals[symbol] = signal_df[['symbol', 'close', 'signal', 'stop_loss', 'take_profit', 
                                             'crossover_up', 'crossover_down', 'short_ma', 'long_ma']]
                
                logger.info(f"Generated MA crossover signals for {symbol}")
            
            except Exception as e:
                logger.error(f"Error generating signals for {symbol}: {e}")
                signals[symbol] = pd.DataFrame()
        
        return signals