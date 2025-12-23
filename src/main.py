#!/usr/bin/env python
"""
Main entry point for the AI Trading System.
This script provides a command-line interface for different components
of the trading system including data collection, model training,
backtesting, and live trading.
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

# Set up paths
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

try:
    from src.utils.logger import setup_logger
    from src.data_collection.market_data import MarketDataCollector
    from src.models.model_factory import ModelFactory
    from src.strategy.strategy_factory import StrategyFactory
    from src.execution.backtest_engine import BacktestEngine
    from src.execution.live_trader import LiveTrader
    
    # Import conditionally based on command
    import config
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure you've created config.py from config_example.py and installed required packages.")
    sys.exit(1)


def setup_arg_parser():
    """Set up command line argument parser."""
    parser = argparse.ArgumentParser(description='AI Trading System')
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Data collection command
    data_parser = subparsers.add_parser('collect-data', help='Collect market data')
    data_parser.add_argument('--symbols', nargs='+', default=config.TRADING['default_symbols'],
                         help='Symbols to collect data for')
    data_parser.add_argument('--period', default=config.TRADING['lookback_period'],
                         help='Period to collect data for (e.g., 2y, 5y)')
    data_parser.add_argument('--interval', default=config.TRADING['default_timeframe'],
                         help='Data interval (e.g., 1d, 1h)')
    
    # Model training command
    train_parser = subparsers.add_parser('train', help='Train a machine learning model')
    train_parser.add_argument('--model', choices=['linear', 'random_forest', 'xgboost', 'lstm', 'ensemble'],
                           required=True, help='Model type to train')
    train_parser.add_argument('--symbols', nargs='+', default=config.TRADING['default_symbols'],
                           help='Symbols to train on')
    train_parser.add_argument('--period', default=config.TRADING['lookback_period'],
                           help='Period to train on (e.g., 2y, 5y)')
    train_parser.add_argument('--features', nargs='+', default=config.ML['default_features'],
                           help='Features to use for training')
    
    # Backtesting command
    backtest_parser = subparsers.add_parser('backtest', help='Backtest a trading strategy')
    backtest_parser.add_argument('--strategy', choices=['ma_crossover', 'rsi', 'ml_strategy', 'ml_ensemble'],
                              required=True, help='Strategy to backtest')
    backtest_parser.add_argument('--symbols', nargs='+', default=config.TRADING['default_symbols'],
                              help='Symbols to backtest on')
    backtest_parser.add_argument('--start-date', required=True, help='Start date for backtesting (YYYY-MM-DD)')
    backtest_parser.add_argument('--end-date', default=datetime.now().strftime('%Y-%m-%d'),
                              help='End date for backtesting (YYYY-MM-DD)')
    backtest_parser.add_argument('--capital', type=float, default=config.BACKTESTING['default_initial_capital'],
                              help='Initial capital for backtesting')
    
    # Live trading command
    live_parser = subparsers.add_parser('trade', help='Run live trading')
    live_parser.add_argument('--strategy', choices=['ma_crossover', 'rsi', 'ml_strategy', 'ml_ensemble'],
                          required=True, help='Strategy to use for trading')
    live_parser.add_argument('--symbols', nargs='+', default=config.TRADING['default_symbols'],
                          help='Symbols to trade')
    live_parser.add_argument('--risk-level', choices=['low', 'medium', 'high'],
                          default='low', help='Risk level for trading')
    
    return parser


def main():
    """Main function to parse arguments and execute commands."""
    parser = setup_arg_parser()
    args = parser.parse_args()
    
    # Setup logger
    logger = setup_logger(config.LOGGING['level'], config.LOGGING['log_to_file'])
    
    if not args.command:
        parser.print_help()
        return
    
    logger.info(f"Starting AI Trading System - Command: {args.command}")
    
    try:
        if args.command == 'collect-data':
            collector = MarketDataCollector()
            logger.info(f"Collecting data for {args.symbols} with {args.interval} interval for {args.period}")
            collector.collect_historical_data(args.symbols, args.period, args.interval)
            
        elif args.command == 'train':
            model_factory = ModelFactory()
            logger.info(f"Training {args.model} model for {args.symbols}")
            model = model_factory.create_model(args.model)
            model.train(args.symbols, args.features, args.period)
            
        elif args.command == 'backtest':
            strategy_factory = StrategyFactory()
            strategy = strategy_factory.create_strategy(args.strategy, config)
            backtest_engine = BacktestEngine(initial_capital=args.capital)
            logger.info(f"Backtesting {args.strategy} on {args.symbols} from {args.start_date} to {args.end_date}")
            results = backtest_engine.run(strategy, args.symbols, args.start_date, args.end_date)
            backtest_engine.analyze_results(results)
            
        elif args.command == 'trade':
            strategy_factory = StrategyFactory()
            strategy = strategy_factory.create_strategy(args.strategy, config)
            live_trader = LiveTrader(strategy, risk_level=args.risk_level)
            logger.info(f"Starting live trading with {args.strategy} on {args.symbols} with {args.risk_level} risk")
            live_trader.run(args.symbols)
            
    except Exception as e:
        logger.error(f"Error executing command: {e}", exc_info=True)
        return 1
    
    logger.info("Command completed successfully")
    return 0


if __name__ == '__main__':
    sys.exit(main())