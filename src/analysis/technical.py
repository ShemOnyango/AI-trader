import numpy as np
import pandas as pd
import ta
from ta.trend import SMAIndicator, EMAIndicator, MACD, ADXIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator, VolumeWeightedAveragePrice

from ..utils.logger import get_logger

logger = get_logger(__name__)

STANDARD_INDICATORS = [
    'sma', 'ema', 'macd', 'rsi', 'bollinger_bands',
    'atr', 'adx', 'stoch', 'obv', 'returns',
    'momentum', 'volatility', 'vwap'
]


class TechnicalAnalyzer:
    """Optimized class for calculating technical indicators."""
    
    def __init__(self, df=None):
        self.df = df
        self._precomputed = {}
    
    def set_data(self, df):
        self.df = df
        self._precomputed.clear()
    
    def _precompute_common(self, df, indicators):
        if 'returns' in indicators or 'volatility' in indicators:
            if 'close' not in df.columns:
                return

            close = df['close']
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]  # Make sure it's a Series
            close = pd.to_numeric(close, errors='coerce').replace([np.inf, -np.inf], np.nan)

            if close.isnull().all() or len(close) < 2:
                return

            if 'return' not in self._precomputed:
                # FIX: Split into separate replacements
                returns = close.pct_change()
                returns = returns.replace(np.inf, np.nan)  # Replace inf first
                returns = returns.replace(-np.inf, np.nan)  # Then replace -inf
                self._precomputed['return'] = returns

            if 'log_return' not in self._precomputed:
                # FIX: Split into separate replacements
                log_returns = np.log(close / close.shift(1))
                log_returns = log_returns.replace(np.inf, np.nan)  # Replace inf first
                log_returns = log_returns.replace(-np.inf, np.nan)  # Then replace -inf
                self._precomputed['log_return'] = log_returns

    def validate_features(self, df, required_features):
        """Ensure all required features exist, create missing ones with zeros"""
        for feature in required_features:
            if feature not in df.columns:
                logger.warning(f"Creating zero-filled '{feature}' column")
                df[feature] = 0.0
        return df
    
    def calculate_indicators(self, indicators=None, require_all=False):
        if indicators is None:
            indicators = STANDARD_INDICATORS
            
        if self.df is None or self.df.empty:
            logger.error("No data provided to calculate indicators")
            return None

        df = self.df.copy()
        df = df[~df.index.duplicated(keep='first')]  # Drop duplicated index labels
        df = df.loc[:, ~df.columns.duplicated()]     # Drop duplicated columns
        df = df.drop_duplicates()                    # Drop full duplicated rows

        self._precomputed.clear()

        # Normalize column names
        mapping = {
            'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Price': 'close', 'Last': 'close',
            'Volume': 'volume', 'Vol': 'volume', 'Dividends': 'dividends', 'Stock Splits': 'splits', 'Splits': 'splits'
        }
        lower_mapping = {k.lower(): v for k, v in mapping.items()}
        for col in df.columns:
            col_lower = col.lower()
            if col_lower in lower_mapping and lower_mapping[col_lower] not in df.columns:
                df[lower_mapping[col_lower]] = df[col]
                logger.info(f"Mapped '{col}' to '{lower_mapping[col_lower]}'")

        # ==== VALIDATION & FALLBACK ====
        if 'close' not in df.columns:
            logger.error("Missing critical 'close' column - cannot calculate indicators")
            return None

        for col in ['open', 'high', 'low', 'volume']:
            if col not in df.columns:
                df[col] = df['close']
                logger.warning(f"Created '{col}' from 'close' as fallback")

        for col in ['dividends', 'splits']:
            if col not in df.columns:
                df[col] = 0.0
                logger.warning(f"Added missing column {col} with default values")

        # ==== DEFAULT INDICATORS ====
        if indicators is None:
            indicators = [
                'sma', 'ema', 'macd', 'rsi', 'bollinger_bands',
                'atr', 'adx', 'stoch', 'obv', 'returns',
                'momentum', 'volatility', 'vwap'
            ]

        self._precompute_common(df, indicators)

        handler_map = {
            'sma': self._add_sma,
            'ema': self._add_ema,
            'macd': self._add_macd,
            'rsi': self._add_rsi,
            'bollinger_bands': self._add_bollinger_bands,
            'atr': self._add_atr,
            'adx': self._add_adx,
            'stoch': self._add_stochastic,
            'obv': self._add_obv,
            'vwap': self._add_vwap,
            'returns': self._add_returns,
            'momentum': self._add_momentum,
            'volatility': self._add_volatility,
        }

        for indicator in indicators:
            func = handler_map.get(indicator)
            if func:
                try:
                    func(df)
                except Exception as e:
                    logger.error(f"Failed to calculate {indicator}: {e}")
            else:
                logger.warning(f"Unknown indicator requested: {indicator}")

        # ==== ROBUST NAN HANDLING ====
        df = df.ffill().bfill()

        # Fill remaining NaNs with 0
        try:
            nan_count_before = df.isna().sum().sum()
        except Exception as e:
            logger.error(f"Error counting NaNs: {e}")
            nan_count_before = 0
        
        nan_count_after = df.isna().sum().sum()

        if nan_count_before > 0:
            logger.info(f"Filled {nan_count_before} NaNs in technical indicators")
            
        if nan_count_after > 0:
            logger.warning(f"{nan_count_after} residual NaNs after filling")
        
        if require_all:
            required_features = list(handler_map.keys())
            df = self.validate_features(df, required_features)


        self.df = df
        return df

    # Optimized indicator calculation methods
    def _add_sma(self, df, periods=[20, 50, 200]):
        if 'close' not in df.columns:
            logger.error("Missing 'close' for SMA")
            return

        for period in periods:
            col = f'sma_{period}'
            if col in df.columns:
                continue
            df[col] = df['close'].rolling(period).mean() if len(df) >= period else df['close'].expanding().mean()
            logger.info(f"Calculated {col}")


    def _add_ema(self, df, periods=[12, 26, 50]):
        if 'close' not in df.columns:
            logger.error("Missing 'close' for EMA")
            return

        for period in periods:
            col = f'ema_{period}'
            if col in df.columns:
                continue
            df[col] = df['close'].ewm(span=period, adjust=False).mean() if len(df) >= period else df['close'].expanding().mean()

    def _add_macd(self, df, fast_period=12, slow_period=26, signal_period=9):
        if 'close' not in df.columns or len(df) < slow_period:
            return
            
        if 'macd' not in df:
            fast_ema = df['close'].ewm(span=fast_period, adjust=False).mean()
            slow_ema = df['close'].ewm(span=slow_period, adjust=False).mean()
            macd_line = fast_ema - slow_ema
            signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
            
            df['macd'] = macd_line
            df['macd_signal'] = signal_line
            df['macd_diff'] = macd_line - signal_line

    def _add_rsi(self, df, periods=[14, 7, 21]):
        if 'close' not in df.columns:
            logger.error("Missing 'close' for RSI")
            return

        for period in periods:
            col = f'rsi_{period}'
            if col in df.columns:
                continue
            try:
                if len(df) < period:
                    df[col] = 50
                    continue
                delta = df['close'].diff()
                gain = delta.clip(lower=0)
                loss = -delta.clip(upper=0)
                avg_gain = gain.rolling(period).mean()
                avg_loss = loss.rolling(period).mean()
                rs = avg_gain / avg_loss
                df[col] = 100 - (100 / (1 + rs))
            except Exception as e:
                logger.error(f"RSI {col} failed: {e}")
                df[col] = 50

    def _add_bollinger_bands(self, df, window=20, window_dev=2):
        if 'close' not in df.columns or len(df) < window:
            return
            
        if 'bb_middle' not in df:
            sma = df['close'].rolling(window).mean()
            std = df['close'].rolling(window).std()
            
            df['bb_middle'] = sma
            df['bb_upper'] = sma + (std * window_dev)
            df['bb_lower'] = sma - (std * window_dev)

    def _add_atr(self, df, window=14):
        if not all(col in df.columns for col in ['high', 'low', 'close']):
            return
        if len(df) < window:
            return
            
        col_name = f'atr_{window}'
        if col_name not in df:
            high_low = df['high'] - df['low']
            high_close = np.abs(df['high'] - df['close'].shift())
            low_close = np.abs(df['low'] - df['close'].shift())
            
            true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            df[col_name] = true_range.rolling(window).mean()

    def _add_adx(self, df, window=14):
        if not all(col in df.columns for col in ['high', 'low', 'close']):
            return
        if len(df) < 2 * window:
            return
            
        if f'adx_{window}' not in df:
            # Vectorized ADX calculation
            up_move = df['high'].diff()
            down_move = df['low'].shift() - df['low']
            up_move = up_move.where(up_move > down_move, 0)
            down_move = down_move.where(down_move > up_move, 0)
            
            tr = pd.concat([
                df['high'] - df['low'],
                abs(df['high'] - df['close'].shift()),
                abs(df['low'] - df['close'].shift())
            ], axis=1).max(axis=1)
            
            atr = tr.rolling(window).mean()
            pos_di = 100 * (up_move.rolling(window).mean() / atr)
            neg_di = 100 * (down_move.rolling(window).mean() / atr)
            
            dx = 100 * np.abs(pos_di - neg_di) / (pos_di + neg_di)
            df[f'adx_{window}'] = dx.rolling(window).mean()
            df[f'adx_pos_{window}'] = pos_di
            df[f'adx_neg_{window}'] = neg_di

    def _add_stochastic(self, df, window=14, smooth_window=3):
        if not all(col in df.columns for col in ['high', 'low', 'close']):
            return
        if len(df) < window + smooth_window:
            return
            
        if f'stoch_k_{window}' not in df:
            low_min = df['low'].rolling(window).min()
            high_max = df['high'].rolling(window).max()
            
            stoch_k = 100 * ((df['close'] - low_min) / (high_max - low_min))
            df[f'stoch_k_{window}'] = stoch_k
            df[f'stoch_d_{window}'] = stoch_k.rolling(smooth_window).mean()

    def _add_obv(self, df):
        if not all(col in df.columns for col in ['close', 'volume']):
            return
            
        if 'obv' not in df:
            price_diff = df['close'].diff()
            obv = (price_diff.apply(np.sign) * df['volume']).fillna(0).cumsum()
            df['obv'] = obv

    def _add_vwap(self, df):
        if not all(col in df.columns for col in ['high', 'low', 'close', 'volume']):
            return
            
        if 'vwap' not in df:
            typical_price = (df['high'] + df['low'] + df['close']) / 3
            cumulative_tp_vol = (typical_price * df['volume']).cumsum()
            cumulative_vol = df['volume'].cumsum()
            df['vwap'] = cumulative_tp_vol / cumulative_vol

    def _add_returns(self, df, periods=[1, 5, 10, 21, 63]):
        if 'close' not in df.columns:
            return
            
        # Use precomputed returns if available
        if 'return' in self._precomputed:
            returns = self._precomputed.get('return')
            if returns is not None and len(returns) == len(df):
                df['return'] = returns
            else:
                df['return'] = df['close'].pct_change().fillna(0)
        else:
            df['return'] = df['close'].pct_change()
        
        # Add alias for compatibility with models expecting 'returns'
        df['returns'] = df['return']
            
        if 'log_return' in self._precomputed:
            df['log_return'] = self._precomputed['log_return']
        else:
            df['log_return'] = np.log(df['close'] / df['close'].shift(1))
        
        # Vectorized multi-period returns
        for period in periods:
            if len(df) < period + 1:
                continue
                
            if f'return_{period}d' not in df:
                df[f'return_{period}d'] = df['close'].pct_change(periods=period)
                
            if f'log_return_{period}d' not in df:
                df[f'log_return_{period}d'] = np.log(df['close'] / df['close'].shift(period))

    def _add_momentum(self, df, periods=[1, 5, 10, 21, 63]):
        if 'close' not in df.columns:
            return
            
        for period in periods:
            if len(df) < period + 1:
                continue
                
            col_name = f'roc_{period}'
            if col_name not in df:
                df[col_name] = (df['close'] - df['close'].shift(period)) / df['close'].shift(period) * 100

    def _add_volatility(self, df, windows=[5, 10, 21, 63]):
        if 'close' not in df.columns:
            return
        if 'log_return' not in df.columns:
            df['log_return'] = np.log(df['close'] / df['close'].shift(1))

        log_returns = df['log_return']

        for window in windows:
            col = f'volatility_{window}d'
            if col in df.columns:
                continue
            if len(df) < window:
                df[col] = log_returns.expanding().std() * np.sqrt(252)
                logger.info(f"Used expanding volatility for {col}")
            else:
                df[col] = log_returns.rolling(window).std() * np.sqrt(252)


    def add_technical_indicators(df, require_all=False):
        analyzer = TechnicalAnalyzer(df)
        try:
            return analyzer.calculate_indicators(require_all=require_all)
        except Exception as e:
            logger.critical(f"Technical indicator calculation failed: {e}")
            df['INDICATOR_ERROR'] = True
            return df