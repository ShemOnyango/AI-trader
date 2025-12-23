"""
Base strategy module with integrated risk management.

This module provides a base class for trading strategies with advanced risk controls.
"""

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Optional

from ..analysis.risk_metrics import RiskMetrics
from ..utils.logger import get_logger

logger = get_logger(__name__)


class BaseStrategy(ABC):
    """Base class for trading strategies with integrated risk management."""

    def __init__(self, name: str = "BaseStrategy", risk_params: Optional[Dict] = None):
        self.name = name
        self.positions = {}
        self.orders = []
        self.risk_metrics = RiskMetrics()

        self.risk_params = risk_params or {
            'max_drawdown': 0.2,
            'var_threshold': 0.05,
            'position_size_limit': 0.05,
            'sector_exposure_limit': 0.3,
            'stop_loss_pct': 0.02,
            'take_profit_pct': 0.04
        }

        self.risk_state = {
            'current_var': 0,
            'current_cvar': 0,
            'max_drawdown': 0,
            'sector_exposures': {},
            'volatility': {}
        }

    # ────────────────────────────────────────────────────────────
    # Abstract Method
    # ────────────────────────────────────────────────────────────

    @abstractmethod
    def generate_signals(self, data: Dict) -> Dict:
        pass

    # ────────────────────────────────────────────────────────────
    # Signal Execution
    # ────────────────────────────────────────────────────────────

    def execute_signals(self, signals: Dict, prices: Dict, account, sentiment_data: Optional[Dict[str, float]] = None) -> list:
        """
        Generate orders based on signals, prices, and sentiment data.

        Args:
            signals (Dict): Dictionary of signal data per symbol.
            prices (Dict): Dictionary of current prices per symbol.
            account (dict): Account data including balance.
            sentiment_data (Optional[Dict[str, float]]): Sentiment scores per symbol.

        Returns:
            list: List of order dictionaries.
        """
        orders = []

        for symbol, signal_data in signals.items():
            latest_signal = signal_data.get('signal')
            current_price = prices.get(symbol)

            if latest_signal is None or current_price is None:
                logger.warning(f"Skipping {symbol}: Missing signal or price")
                continue

            # ✅ Validate price value
            if not isinstance(current_price, (int, float)) or current_price <= 0 or pd.isna(current_price):
                logger.error(f"Invalid price for {symbol}: {current_price}")
                continue

            # ✅ Convert signal to numeric
            signal_map = {'buy': 1, 'hold': 0, 'sell': -1}
            numeric_signal = signal_map.get(str(latest_signal).lower(), 0)

            if not self.passes_filters(symbol, account):
                continue

            sentiment_score = sentiment_data.get(symbol) if sentiment_data else None

            position_size = self.calculate_position_size(
                signal=signal_data,
                price=current_price,
                account_balance=account['balance'],
                sentiment_score=sentiment_score
            )

            if position_size <= 0 or pd.isna(position_size) or not np.isfinite(position_size):
                logger.warning(f"Invalid position size for {symbol}. Skipping. Size: {position_size}")
                continue

            order = {
                'symbol': symbol,
                'side': 'buy' if numeric_signal > 0 else 'sell',
                'quantity': position_size,
                'price': current_price
            }

            orders.append(order)
            logger.info(f"Generated order: {order}")

        return orders


    # ────────────────────────────────────────────────────────────
    # Position Sizing
    # ────────────────────────────────────────────────────────────

    def calculate_position_size(self, signal: Dict, price: float, account_balance: float,
                           risk_per_trade: float = 0.02, sentiment_score: Optional[float] = None) -> int:
        symbol = signal.get('symbol')
        
        # Debugging block
        logger.debug(f"[Position Sizing] symbol: {symbol}, price: {price}, account_balance: {account_balance}")
        logger.debug(f"[Position Sizing] signal dict: {signal}")

        # Validate critical inputs
        if (symbol is None or 
            isinstance(symbol, pd.Series) or 
            price is None or 
            account_balance is None or
            not np.isfinite(price) or 
            not np.isfinite(account_balance)):
            logger.error("Missing or invalid required data for position sizing")
            return 0
            
        # Ensure positive values
        if account_balance <= 0:
            logger.error(f"Invalid account balance: {account_balance}")
            return 0
            
        if price <= 0:
            logger.error(f"Invalid price for {symbol}: {price}")
            return 0

        volatility_factor = self._get_volatility_factor(symbol)
        adj_risk = risk_per_trade * volatility_factor
        risk_amount = account_balance * adj_risk

        # Extract and validate stop loss
        stop_loss = signal.get('stop_loss')
        if isinstance(stop_loss, pd.Series):
            stop_loss = stop_loss.iloc[-1]  # Take last value if Series
            
        # Check if stop loss is valid
        if (stop_loss is None or 
            not np.isfinite(stop_loss) or 
            stop_loss <= 0):
            # Compute default stop loss
            stop_loss = price * (1 - self.risk_params['stop_loss_pct'] * volatility_factor)
            logger.debug(f"Using default stop_loss for {symbol}: {stop_loss}")

        stop_loss_distance = abs(price - stop_loss)
        
        # Handle zero distance case
        if stop_loss_distance == 0:
            logger.warning(f"Stop loss distance is zero for {symbol}, defaulting to 1 share")
            return 1

        # Calculate base position size
        position_size = risk_amount / stop_loss_distance

        # Apply position size limits
        max_position_value = account_balance * self.risk_params['position_size_limit']
        position_size = min(position_size, max_position_value / price)

        # Apply sentiment adjustment if available
        if sentiment_score is not None:
            sentiment_weight = self.risk_params.get('sentiment_weight', 0.2)
            max_size = self.risk_params.get('max_position_size', float('inf'))
            
            if sentiment_score > 0.3:
                position_size *= (1 + sentiment_weight)
            elif sentiment_score < -0.3:
                position_size *= (1 - sentiment_weight)
                
            position_size = min(position_size, max_size / price)

        # Final validation before return
        if (position_size is None or 
            not np.isfinite(position_size) or 
            position_size <= 0):
            logger.warning("Invalid position size (NaN, Inf, or <=0). Returning 0.")
            return 0
            
        return max(1, int(round(position_size)))

    def _get_volatility_factor(self, symbol: str) -> float:
        vol = self.risk_state['volatility'].get(symbol, None)
        if vol is None:
            return 1.0
        if vol > 0.3:
            return 0.5
        elif vol > 0.2:
            return 0.7
        elif vol < 0.1:
            return 1.2
        return 1.0

    # ────────────────────────────────────────────────────────────
    # Risk Evaluation
    # ────────────────────────────────────────────────────────────

    def risk_constraints_violated(self, broker) -> bool:
        account_info = broker.get_account_info()
        self._update_risk_state(broker, account_info)

        if self.risk_state['max_drawdown'] < -self.risk_params['max_drawdown']:
            logger.warning(f"Max drawdown constraint violated: {self.risk_state['max_drawdown']*100:.2f}%")
            return True

        if abs(self.risk_state['current_var']) > self.risk_params['var_threshold']:
            logger.warning(f"VaR constraint violated: {self.risk_state['current_var']*100:.2f}%")
            return True

        for sector, exposure in self.risk_state['sector_exposures'].items():
            if exposure > self.risk_params['sector_exposure_limit']:
                logger.warning(f"Sector exposure constraint violated for {sector}: {exposure*100:.2f}%")
                return True

        return False

    def _update_risk_state(self, broker, account_info):
        returns = self._get_portfolio_returns(broker)
        self.risk_state['current_var'] = self.risk_metrics.calculate_var(returns)
        self.risk_state['current_cvar'] = self.risk_metrics.calculate_cvar(returns)

        if hasattr(broker, 'equity_history'):
            self.risk_state['max_drawdown'] = self.risk_metrics.calculate_max_drawdown(
                broker.equity_history
            )[0]

        self.risk_state['sector_exposures'] = self._calculate_sector_exposures(broker, account_info)
        self._update_volatility_metrics(broker)

    def _get_portfolio_returns(self, account) -> pd.Series:
        return pd.Series(np.random.uniform(-0.05, 0.05, 100))

    def _calculate_sector_exposures(self, broker, account_info) -> Dict:
        sector_exposures = {}
        total_equity = account_info['equity']

        for symbol, position in broker.get_positions().items():
            sector = self._get_sector(symbol)
            value = position['market_value']
            sector_exposures[sector] = sector_exposures.get(sector, 0) + (value / total_equity)

        return sector_exposures

    def _update_volatility_metrics(self, broker):
        self.risk_state['volatility'] = {}
        for symbol, position in broker.get_positions().items():
            if hasattr(broker, 'get_price_history'):
                prices = broker.get_price_history(symbol)
                if len(prices) > 10:
                    returns = prices.pct_change().dropna()
                    self.risk_state['volatility'][symbol] = returns.std() * np.sqrt(252)

    def _get_sector(self, symbol: str) -> str:
        return {
            'AAPL': 'Technology',
            'MSFT': 'Technology',
            'GOOG': 'Technology',
            'JPM': 'Financial',
            'XOM': 'Energy'
        }.get(symbol, 'Unknown')

    def _check_sector_exposure(self, account, symbol: str, new_position_value: float, sector: str) -> bool:
        exposures = self._calculate_sector_exposures(account)
        new_exposure = exposures.get(sector, 0) + (new_position_value / account['equity'])
        return new_exposure <= self.risk_params['sector_exposure_limit']

    # ────────────────────────────────────────────────────────────
    # Config Updaters
    # ────────────────────────────────────────────────────────────

    def update_positions(self, positions: Dict):
        self.positions = positions

    def update_risk_parameters(self, risk_params: Dict):
        self.risk_params.update(risk_params)
        logger.info(f"Updated risk parameters: {self.risk_params}")

    # ────────────────────────────────────────────────────────────
    # Optional Filter (can override)
    # ────────────────────────────────────────────────────────────

    def passes_filters(self, symbol: str, account) -> bool:
        return True  # Override in subclasses if needed
