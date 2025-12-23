"""
Backtesting engine for trading strategies.

This module provides a backtesting engine for evaluating trading strategies
on historical data.
"""

import os
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import numbers

pd.set_option('future.no_silent_downcasting', True)


# Set up paths
root_dir = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.append(str(root_dir))

try:
    import config
    from src.utils.logger import get_logger
    from src.data_collection.market_data import MarketDataCollector
    from src.analysis.technical import TechnicalAnalyzer
    from src.execution.broker import PaperTradingBroker
    from src.utils.visualization import plot_strategy_returns, plot_performance_metrics
except ImportError as e:
    print(f"Error importing modules: {e}")
    # If config not found, use default values
    config = {
        'BACKTESTING': {
            'default_initial_capital': 100000,
            'commission_rate': 0.001,
            'slippage': 0.001
        }
    }
    from ..utils.logger import get_logger

logger = get_logger(__name__)


class BacktestEngine:
    """Backtesting engine for trading strategies."""
    
    def __init__(self, initial_capital=None, commission_rate=None, slippage=None):
        """
        Initialize the backtesting engine.
        
        Args:
            initial_capital (float, optional): Initial capital for backtesting
            commission_rate (float, optional): Commission rate for trades
            slippage (float, optional): Slippage for trades
        """
        # Set default values from config if not provided
        if initial_capital is None:
            initial_capital = config.BACKTESTING.get('default_initial_capital', 100000)
        if commission_rate is None:
            commission_rate = config.BACKTESTING.get('commission_rate', 0.001)
        if slippage is None:
            slippage = config.BACKTESTING.get('slippage', 0.001)
        
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage = slippage
        
        # Initialize broker
        self.broker = PaperTradingBroker(initial_balance=initial_capital)
        
        # Create results directory
        self.results_dir = os.path.join(root_dir, 'results', 'backtest')
        os.makedirs(self.results_dir, exist_ok=True)
    
    def _load_historical_sentiment(self, symbols):
        """
        Load historical sentiment data for symbols using NewsDataCollector.

        Args:
            symbols (list): List of ticker symbols.

        Returns:
            dict: Dictionary mapping symbols to sentiment DataFrames.
        """
        try:
            from src.data_collection.news_data import NewsDataCollector
            collector = NewsDataCollector()
            start = (datetime.now() - timedelta(days=365 * 5)).strftime('%Y-%m-%d')
            end = datetime.now().strftime('%Y-%m-%d')
            return collector.get_historical_sentiment(symbols, start, end)
        except ImportError:
            logger.error("NewsDataCollector not available. Returning empty sentiment data.")
            return {symbol: pd.DataFrame() for symbol in symbols}
        except Exception as e:
            logger.error(f"Error while loading sentiment data: {e}")
            return {symbol: pd.DataFrame() for symbol in symbols}

    def run(self, strategy, symbols, start_date, end_date, interval='1d', source='yahoo', include_sentiment=False):
        if not isinstance(symbols, list):
            symbols = [symbols]

        logger.info(f"Running backtest for {strategy.name} on {symbols} from {start_date} to {end_date}")

        # Reset broker
        self.broker.reset()

        # Prepare dates
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')

        # --- Updated Lookback and Buffer
        lookback_period = strategy.get_required_lookback()
        logger.info(f"Using lookback period: {lookback_period} rows")
        
        buffer_days = max(100, lookback_period * 3)
        buffer_start_dt = start_dt - timedelta(days=buffer_days)
        buffer_start_date = buffer_start_dt.strftime('%Y-%m-%d')

        # Collect market data
        data_collector = MarketDataCollector()
        data = data_collector.collect_historical_data(symbols, period=None, interval=interval, source=source)
        
        for symbol, df in data.items():
            if df is None or df.empty:
                logger.error(f"No data collected for {symbol}")
                continue
            # Ensure 'close' column exists
            if 'close' not in df.columns and 'Close' in df.columns:
                df['close'] = df['Close']
            elif 'close' not in df.columns:
                logger.error(f"Missing 'close' column for {symbol}")

        # Load sentiment if needed
        sentiment_data = self._load_historical_sentiment(symbols) if include_sentiment else None

        # Preprocess with indicators and indexing
        processed_data = {}
        for symbol, df in data.items():
            # Add column normalization if needed
            if 'Close' in df.columns and 'close' not in df.columns:
                df['close'] = df['Close']
                
            if df is None or df.empty:
                logger.warning(f"No data available for {symbol}")
                continue

            tech_analyzer = TechnicalAnalyzer(df)
            df_with_indicators = tech_analyzer.calculate_indicators()
            if df_with_indicators is None:
                continue

            if not isinstance(df_with_indicators.index, pd.DatetimeIndex):
                for col in ['timestamp', 'date']:
                    if col in df_with_indicators.columns:
                        df_with_indicators[col] = pd.to_datetime(df_with_indicators[col])
                        df_with_indicators.set_index(col, inplace=True)
                        break
                else:
                    try:
                        df_with_indicators.index = pd.to_datetime(df_with_indicators.index)
                    except:
                        logger.error(f"Could not convert index to datetime for {symbol}")
                        continue
            
            df_with_indicators = df_with_indicators.sort_index()

            # Filter to buffer range
            df_buffer = df_with_indicators[df_with_indicators.index >= buffer_start_date]
            df_filtered = df_buffer[df_buffer.index >= start_date]
            df_filtered = df_filtered[df_filtered.index <= end_date]

            if df_filtered.empty:
                logger.warning(f"No data available for {symbol} in specified date range")
                continue

            processed_data[symbol] = df_filtered

        if not processed_data:
            logger.error("No data available for backtesting")
            return None

        # Build sorted list of dates
        all_dates = sorted(set().union(*[df.index for df in processed_data.values()]))

        results = {
            'strategy': strategy.name,
            'symbols': symbols,
            'start_date': start_date,
            'end_date': end_date,
            'initial_capital': self.initial_capital,
            'final_capital': None,
            'total_return': None,
            'annual_return': None,
            'sharpe_ratio': None,
            'max_drawdown': None,
            'trades': [],
            'equity_curve': pd.DataFrame(index=all_dates, columns=['equity'])
        }

        # ⏱️ Backtest Loop
        for date in all_dates:
            current_data = {}
            for symbol, df in processed_data.items():
                if df is None or df.empty or date not in df.index:
                    continue
                df_slice = df.loc[:date].tail(lookback_period)
                current_data[symbol] = df_slice

            if not current_data:
                continue

            # Update prices
            current_prices = {
                symbol: df['close'].iloc[-1]
                for symbol, df in current_data.items()
                if 'close' in df.columns and not df['close'].empty
            }
            self.broker.update_prices(current_prices)

            # Generate signals
            if include_sentiment:
                current_sentiment = {
                    symbol: sentiment_data[symbol].loc[:date]
                    for symbol in symbols
                    if symbol in sentiment_data and date in sentiment_data[symbol].index
                }
                signals = strategy.generate_signals(current_data, current_sentiment)
            else:
                signals = strategy.generate_signals(current_data)

            for symbol, df in signals.items():
                if not df.empty:
                    logger.debug(f"{symbol} signal columns: {df.columns.tolist()}")
                    logger.debug(f"{symbol} signal preview:\n{df.tail()}")

            # Execute and record
            executed_orders = self._execute_signals(strategy, signals, current_prices)
            results['trades'].extend(executed_orders)

            account_info = self.broker.get_account_info()
            results['equity_curve'].loc[date, 'equity'] = account_info['equity']

        # Final metrics
        eq = results['equity_curve']['equity']
        eq = eq.ffill().infer_objects(copy=False)
        results['equity_curve']['equity'] = eq.fillna(self.initial_capital)

        final_capital = eq.iloc[-1]
        results['final_capital'] = final_capital
        results['total_return'] = (final_capital / self.initial_capital) - 1
        days = (end_dt - start_dt).days
        results['annual_return'] = (1 + results['total_return']) ** (365 / days) - 1
        daily_returns = results['equity_curve']['equity'].pct_change()
        mean_ret = daily_returns.mean()
        std_ret = daily_returns.std()
        results['sharpe_ratio'] = mean_ret / std_ret * np.sqrt(252) if std_ret else 0

        rolling_max = eq.cummax()
        drawdown = (eq - rolling_max) / rolling_max
        results['max_drawdown'] = drawdown.min()

        self._save_results(results)
        return results
    
    def _execute_signals(self, strategy, signals, prices):
        """
        Execute trading signals.
        
        Args:
            strategy (object): Strategy object
            signals (dict): Dictionary mapping symbols to DataFrames with signals
            prices (dict): Dictionary mapping symbols to current prices
            
        Returns:
            list: List of executed orders
        """
        executed_orders = []
        
        for symbol, signal_df in signals.items():
            if signal_df.empty:
                continue
            
            # Get the latest signal
            latest_signal = signal_df.iloc[-1]
            
            # Get current price
            current_price = prices.get(symbol)
            if current_price is None:
                logger.warning(f"No price information for {symbol}")
                continue
            
            # Get signal type
            signal_type = latest_signal.get('signal')
            if signal_type is None:
                continue
            
            # Get current position
            position = strategy.positions.get(symbol, 0)
            
            # Execute signal
            if signal_type == 'buy' and position <= 0:
                # Calculate position size
                risk_per_trade = 0.02  # 2% risk per trade
                account_info = self.broker.get_account_info()
                position_size = strategy.calculate_position_size(
                    latest_signal, current_price, account_info['balance'], risk_per_trade
                )
                
                # Apply slippage
                executed_price = current_price * (1 + self.slippage)
                
                # Place order
                order = self.broker.place_order(symbol, position_size, 'buy')
                
                if order:
                    # Add slippage and commission
                    order['price_with_slippage'] = executed_price
                    order['commission'] = executed_price * position_size * self.commission_rate
                    
                    # Update position
                    strategy.positions[symbol] = position_size
                    
                    # Add to executed orders
                    executed_orders.append(order)
            
            elif signal_type == 'sell' and position > 0:
                # Apply slippage
                executed_price = current_price * (1 - self.slippage)
                
                # Place order
                order = self.broker.place_order(symbol, position, 'sell')
                
                if order:
                    # Add slippage and commission
                    order['price_with_slippage'] = executed_price
                    order['commission'] = executed_price * position * self.commission_rate
                    
                    # Update position
                    strategy.positions[symbol] = 0
                    
                    # Add to executed orders
                    executed_orders.append(order)
        
        return executed_orders
    
    def _save_results(self, results):
        """
        Save backtest results.
        
        Args:
            results (dict): Backtest results
        """
        # Create results directory with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        strategy_name = results['strategy'].replace(' ', '_').lower()
        result_dir = os.path.join(self.results_dir, f"{strategy_name}_{timestamp}")
        os.makedirs(result_dir, exist_ok=True)
        
        # Save results summary
        summary = {
            'strategy': results['strategy'],
            'symbols': results['symbols'],
            'start_date': results['start_date'],
            'end_date': results['end_date'],
            'initial_capital': results['initial_capital'],
            'final_capital': results['final_capital'],
            'total_return': results['total_return'],
            'annual_return': results['annual_return'],
            'sharpe_ratio': results['sharpe_ratio'],
            'max_drawdown': results['max_drawdown'],
            'num_trades': len(results['trades'])
        }
        
        summary = {
            k: (
                float(v) if isinstance(v, (numbers.Real, np.floating))
                else int(v) if isinstance(v, (numbers.Integral, np.integer))
                else str(v) if isinstance(v, (np.datetime64, pd.Timestamp))
                else v
            )
            for k, v in summary.items()
        }
        
        with open(os.path.join(result_dir, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=4)
        
        # Save equity curve
        results['equity_curve'].to_csv(os.path.join(result_dir, 'equity_curve.csv'))
        
        # Save trades
        trades_df = pd.DataFrame(results['trades'])
        if not trades_df.empty:
            trades_df.to_csv(os.path.join(result_dir, 'trades.csv'), index=False)
        
        # Generate and save plots
        self._generate_plots(results, result_dir)
        
        logger.info(f"Backtest results saved to {result_dir}")
    
    def _generate_plots(self, results, result_dir):
        """
        Generate and save plots.
        
        Args:
            results (dict): Backtest results
            result_dir (str): Directory to save plots
        """
        # Plot equity curve
        plt.figure(figsize=(12, 6))
        plt.plot(results['equity_curve'].index, results['equity_curve']['equity'])
        plt.title(f"Equity Curve - {results['strategy']}")
        plt.xlabel('Date')
        plt.ylabel('Equity ($)')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(result_dir, 'equity_curve.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot daily returns
        plt.figure(figsize=(12, 6))

        # ✅ Safeguard: Compute daily_return if missing
        eq_curve = results.get('equity_curve')
        if 'daily_return' not in eq_curve.columns:
            eq_curve['daily_return'] = eq_curve['equity'].pct_change()

        plt.plot(eq_curve.index, eq_curve['daily_return'])
        plt.title(f"Daily Returns - {results['strategy']}")
        plt.xlabel('Date')
        plt.ylabel('Return (%)')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(result_dir, 'daily_returns.png'), dpi=300, bbox_inches='tight')
        plt.close()

        
        # Plot drawdown
        equity = results['equity_curve']['equity']
        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max * 100
        
        plt.figure(figsize=(12, 6))
        plt.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
        plt.plot(drawdown.index, drawdown, color='red', alpha=0.5)
        plt.title(f"Drawdown - {results['strategy']}")
        plt.xlabel('Date')
        plt.ylabel('Drawdown (%)')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(result_dir, 'drawdown.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot performance metrics
        metrics = {
            'Annual Return': results['annual_return'] * 100,
            'Total Return': results['total_return'] * 100,
            'Sharpe Ratio': results['sharpe_ratio'],
            'Max Drawdown': results['max_drawdown'] * 100,
            'Number of Trades': len(results['trades'])
        }
        
        plt.figure(figsize=(10, 6))
        
        # Create bar colors
        colors = ['green' if v >= 0 else 'red' for v in metrics.values()]
        
        # Create bars
        bars = plt.bar(metrics.keys(), metrics.values(), color=colors, alpha=0.7)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom')
        
        plt.title(f"Performance Metrics - {results['strategy']}")
        plt.ylabel('Value')
        plt.grid(True, alpha=0.3, axis='y')
        plt.savefig(os.path.join(result_dir, 'performance_metrics.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def analyze_results(self, results):
        """
        Analyze backtest results.
        
        Args:
            results (dict): Backtest results
        """
        if results is None:
            logger.error("No results to analyze")
            return
        
        # Print summary
        print("\n" + "="*50)
        print(f"Backtest Results: {results['strategy']}")
        print("="*50)
        print(f"Symbols: {', '.join(results['symbols'])}")
        print(f"Period: {results['start_date']} to {results['end_date']}")
        print(f"Initial Capital: ${results['initial_capital']:,.2f}")
        print(f"Final Capital: ${results['final_capital']:,.2f}")
        print(f"Total Return: {results['total_return']*100:.2f}%")
        print(f"Annual Return: {results['annual_return']*100:.2f}%")
        print(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
        print(f"Maximum Drawdown: {results['max_drawdown']*100:.2f}%")
        print(f"Number of Trades: {len(results['trades'])}")
        print("="*50)
        
        # Calculate additional metrics if trades exist
        if results['trades']:
            trades_df = pd.DataFrame(results['trades'])
            
            # Calculate win rate
            trades_df['profit'] = 0.0
            
            for i, trade in trades_df.iterrows():
                if trade['side'] == 'buy':
                    # This is an entry, find the corresponding exit
                    symbol = trade['symbol']
                    entry_price = trade['filled_price']
                    entry_qty = trade['filled_qty']
                    
                    # Find the next sell for this symbol
                    exits = trades_df[(trades_df['symbol'] == symbol) & 
                                      (trades_df['side'] == 'sell') & 
                                      (trades_df.index > i)]
                    
                    if not exits.empty:
                        exit_trade = exits.iloc[0]
                        exit_price = exit_trade['filled_price']
                        
                        # Calculate profit
                        profit = (exit_price - entry_price) * entry_qty
                        trades_df.loc[i, 'profit'] = profit
                        trades_df.loc[exit_trade.name, 'profit'] = 0  # To avoid double counting
            
            # Calculate win rate
            winning_trades = trades_df[trades_df['profit'] > 0]
            losing_trades = trades_df[trades_df['profit'] < 0]
            
            if len(winning_trades) + len(losing_trades) > 0:
                win_rate = len(winning_trades) / (len(winning_trades) + len(losing_trades))
                
                # Calculate average win and loss
                avg_win = winning_trades['profit'].mean() if len(winning_trades) > 0 else 0
                avg_loss = abs(losing_trades['profit'].mean()) if len(losing_trades) > 0 else 0
                
                # Calculate profit factor
                profit_factor = (winning_trades['profit'].sum() / abs(losing_trades['profit'].sum())) if losing_trades['profit'].sum() != 0 else float('inf')
                
                print(f"Win Rate: {win_rate*100:.2f}%")
                print(f"Average Win: ${avg_win:.2f}")
                print(f"Average Loss: ${avg_loss:.2f}")
                print(f"Profit Factor: {profit_factor:.2f}")
                print("="*50)



if __name__ == "__main__":
    from src.execution.backtest_engine import BacktestEngine
    from src.strategy.ml_ensemble_strategy import MLEnsembleStrategy  # Updated import

    # Initialize engine
    engine = BacktestEngine()
    
    # Initialize ML Ensemble strategy
    strategy = MLEnsembleStrategy(
        model_types=['linear', 'xgboost', 'random_forest'],  # List of models to ensemble
        threshold=0.015,  # More conservative threshold
        stop_loss=0.02,
        take_profit=0.04,
        sentiment_threshold=0.3,
        sentiment_weight=0.25
    )
    
    # Train models first (optional but recommended)
    print("Training ensemble models...")
    train_results = strategy.train_models(
        symbols=["AAPL", "ETH"],
        period='10y',
        interval='1d'
    )
    print("Training complete")
    
    # Run backtest
    print("Starting backtest...")
    results = engine.run(
        strategy,
        symbols=["AAPL", "ETH"],
        start_date="2010-01-01",
        end_date="2024-12-31",
        interval="1d",
        include_sentiment=True  # Enable sentiment analysis
    )
    
    # Analyze results
    if results:
        engine.analyze_results(results)