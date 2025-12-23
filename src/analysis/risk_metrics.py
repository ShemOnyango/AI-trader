# src/analysis/risk_metrics.py
import numpy as np
import pandas as pd
import logging
from typing import Dict, Tuple, Optional

logger = logging.getLogger(__name__)

class RiskMetrics:
    """Advanced risk metric calculations for trading systems"""
    
    @staticmethod
    def calculate_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Calculate Value at Risk (VaR) using historical simulation method
        Args:
            returns: Series of portfolio returns
            confidence_level: Confidence level (e.g., 0.95 for 95%)
        Returns:
            VaR at specified confidence level
        """
        if returns.empty:
            logger.warning("Empty returns series for VaR calculation")
            return 0.0
            
        return np.percentile(returns, 100 * (1 - confidence_level))
    
    @staticmethod
    def calculate_cvar(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Calculate Conditional Value at Risk (CVaR)
        Args:
            returns: Series of portfolio returns
            confidence_level: Confidence level
        Returns:
            CVaR at specified confidence level
        """
        if returns.empty:
            logger.warning("Empty returns series for CVaR calculation")
            return 0.0
            
        var = RiskMetrics.calculate_var(returns, confidence_level)
        tail_losses = returns[returns <= var]
        return tail_losses.mean()
    
    @staticmethod
    def calculate_max_drawdown(equity_curve: pd.Series) -> Tuple[float, float, float]:
        """
        Calculate maximum drawdown and related metrics
        Args:
            equity_curve: Series of portfolio equity values
        Returns:
            (max_drawdown, drawdown_duration, recovery_factor)
        """
        if isinstance(equity_curve, list):
            equity_curve = pd.Series(equity_curve)

        if equity_curve.empty or len(equity_curve) < 2:
            logger.warning("Insufficient data for drawdown calculation")
            return 0.0, 0.0, 0.0

        # Handle zero starting equity
        if equity_curve.iloc[0] == 0:
            logger.warning("Starting equity is zero, cannot calculate drawdown")
            return 0.0, 0.0, 0.0

        cumulative_max = equity_curve.cummax()
        drawdown = (equity_curve - cumulative_max) / cumulative_max
        max_drawdown = drawdown.min()
        
        # Calculate drawdown duration
        drawdown_duration = (drawdown == 0).astype(int).cumsum()
        
        # Safely calculate recovery factor
        total_return = equity_curve.iloc[-1] / equity_curve.iloc[0] - 1
        if total_return <= 0:  # Negative or zero total return
            recovery_factor = 0.0
        else:
            try:
                recovery_factor = abs(max_drawdown) / total_return
            except ZeroDivisionError:
                recovery_factor = 0.0
        
        return max_drawdown, drawdown_duration.max(), recovery_factor
    
    @staticmethod
    def calculate_portfolio_beta(portfolio_returns: pd.Series, 
                                benchmark_returns: pd.Series,
                                lookback: int = 252) -> float:
        """
        Calculate portfolio beta relative to benchmark
        Args:
            portfolio_returns: Daily portfolio returns
            benchmark_returns: Daily benchmark returns (e.g., SPY)
            lookback: Number of trading days to consider
        Returns:
            Beta coefficient
        """
        if len(portfolio_returns) < lookback or len(benchmark_returns) < lookback:
            logger.warning("Insufficient data for beta calculation")
            return 1.0
            
        merged = pd.concat([portfolio_returns, benchmark_returns], axis=1).dropna()
        if len(merged) < lookback:
            return 1.0
            
        cov = merged.iloc[-lookback:].cov().iloc[0,1]
        var = merged.iloc[-lookback:,1].var()
        return cov / var
    
    @staticmethod
    def calculate_greeks(position_prices: pd.Series, 
                        underlying_prices: pd.Series,
                        risk_free_rate: float = 0.02) -> Dict[str, float]:
        """
        Calculate option-like Greeks for a position
        Args:
            position_prices: Historical prices of the position
            underlying_prices: Prices of the underlying asset
            risk_free_rate: Annual risk-free rate
        Returns:
            Dictionary with delta, gamma, vega, theta
        """
        # Simplified implementation - real-world would use Black-Scholes
        returns = position_prices.pct_change().dropna()
        delta = returns.corr(underlying_prices.pct_change().dropna())
        
        # Gamma as rate of change of delta
        rolling_delta = underlying_prices.rolling(5).corr(position_prices)
        gamma = rolling_delta.diff().mean()
        
        # Vega as sensitivity to volatility
        vol_returns = returns.rolling(5).std()
        vega = returns.corr(vol_returns)
        
        # Theta as time decay (position's autocorrelation)
        theta = returns.autocorr(lag=1)
        
        return {
            'delta': delta,
            'gamma': gamma,
            'vega': vega,
            'theta': theta
        }
    
    @staticmethod
    def calculate_risk_adjusted_metrics(returns: pd.Series, 
                                       risk_free_rate: float = 0.02) -> Dict[str, float]:
        """
        Calculate risk-adjusted performance metrics
        Args:
            returns: Series of portfolio returns
            risk_free_rate: Annual risk-free rate
        Returns:
            Dictionary with Sharpe, Sortino, Calmar ratios
        """
        if returns.empty:
            return {
                'sharpe': 0.0,
                'sortino': 0.0,
                'calmar': 0.0
            }
        
        excess_returns = returns - risk_free_rate / 252
        sharpe = excess_returns.mean() / returns.std() * np.sqrt(252)
        
        # Sortino uses only downside deviation
        downside_returns = returns[returns < 0]
        downside_dev = downside_returns.std() if not downside_returns.empty else 0
        sortino = excess_returns.mean() / downside_dev * np.sqrt(252) if downside_dev > 0 else 0
        
        # Calmar uses max drawdown
        equity_index = (1 + returns).cumprod()
        try:
            max_drawdown = (equity_index / equity_index.cummax() - 1).min()
            calmar = excess_returns.mean() * 252 / abs(max_drawdown) if max_drawdown < 0 else 0
        except ZeroDivisionError:
            calmar = 0
        
        return {
            'sharpe': sharpe,
            'sortino': sortino,
            'calmar': calmar
        }