"""
Strategy factory module.

This module provides a factory class for creating different types of trading
strategies.
"""

import logging
import os
from pathlib import Path

# Set up paths
root_dir = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.append(str(root_dir))

from .ml_strategy import MLStrategy
from .ma_crossover_strategy import MACrossoverStrategy
from .ml_ensemble_strategy import MLEnsembleStrategy
from .base_strategy import BaseStrategy
from src.analysis.risk_metrics import RiskMetrics


try:
    from src.utils.logger import get_logger
    from src.strategy.ma_crossover_strategy import MACrossoverStrategy
    from src.strategy.rsi_strategy import RSIStrategy
    from src.strategy.ml_strategy import MLStrategy
    from src.strategy.ml_ensemble_strategy import MLEnsembleStrategy
except ImportError as e:
    print(f"Error importing strategy modules: {e}")


logger = get_logger(__name__)

STRATEGY_MAP = {
    'ml': MLStrategy,
    'ma_crossover': MACrossoverStrategy,
    'ml_ensemble': MLEnsembleStrategy,
    'rsi': RSIStrategy,
    'base': BaseStrategy,
}

class StrategyFactory:
    """Factory class for creating trading strategies."""
    
    def __init__(self):
        """Initialize the StrategyFactory."""
        pass
    
    def create_strategy(self, strategy_type, **kwargs):
        """
        Create a strategy of the specified type.
        
        Args:
            strategy_type (str): Type of strategy to create
                ('ma_crossover', 'rsi', 'ml_strategy', 'ml_ensemble')
            **kwargs: Additional keyword arguments for the strategy
        
        Returns:
            object: Strategy instance
        
        Raises:
            ValueError: If strategy_type is not recognized
        """
        logger.info(f"Creating strategy of type: {strategy_type}")
        
        if strategy_type == 'ma_crossover':
            return MACrossoverStrategy(**kwargs)
        elif strategy_type == 'rsi':
            return RSIStrategy(**kwargs)
        elif strategy_type == 'ml_strategy':
            return MLStrategy(**kwargs)
        elif strategy_type == 'ml_ensemble':
            return MLEnsembleStrategy(**kwargs)
        else:
            error_msg = f"Unsupported strategy type: {strategy_type}"
            logger.error(error_msg)
            raise ValueError(error_msg)
    
    @staticmethod
    def create_strategy(strategy_type: str, config: dict) -> BaseStrategy:
        strategy_class = STRATEGY_MAP.get(strategy_type)
        if not strategy_class:
            raise ValueError(f"Invalid strategy type: {strategy_type}")
        
        # Initialize strategy with risk parameters
        strategy = strategy_class(
            risk_params={
                'max_drawdown': config.RISK.get('max_drawdown', 0.2),
                'var_threshold': config.RISK.get('var_threshold', 0.05),
                'beta_limit': config.RISK.get('beta_limit', 1.5)

            }
        )
        
        # Add risk metrics calculator
        strategy.risk_metrics = RiskMetrics
        
        return strategy