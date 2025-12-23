"""
Live trading module with full strategy integration.

This module implements a live trading system using the specified strategy,
broker, and risk management rules, aligned with backtest engine functionality.
"""

import os
import time
import json
import threading
import logging
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import numpy as np

# Set up paths
root_dir = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.append(str(root_dir))

try:
    import config
    from src.utils.logger import get_logger
    from src.data_collection.news_data import NewsDataCollector
    from src.data_collection.market_data import MarketDataCollector
    from src.analysis.technical import TechnicalAnalyzer
    from src.execution.broker import create_broker
    from src.analysis.risk_metrics import RiskMetrics
except ImportError as e:
    print(f"Error importing modules: {e}")
    # If config not found, use default values
    config = {
        'BROKER': {
            'name': 'paper_trading' 
        },
        'RISK': {
            'max_position_size': 0.05,
            'max_portfolio_risk': 0.02,
            'stop_loss_pct': 0.02,
            'take_profit_pct': 0.04,
            'max_open_positions': 10,
            'volatility_pause_threshold': 0.03
        },
        'TRADING': {
            'market_hours': {
                'start': '09:30',
                'end': '16:00'
            }
        }
    }
    from ..utils.logger import get_logger

logger = get_logger(__name__)


class LiveTrader:
    """Live trading system with full strategy integration."""
    
    def __init__(self, strategy, broker_type=None, risk_level='medium', sentiment_window='1h', sentiment_analyzer=None):
        """
        Initialize the live trading system.
        
        Args:
            strategy (object): Strategy object with generate_signals method
            broker_type (str, optional): Type of broker to use
                ('paper_trading', 'alpaca', 'interactive_brokers')
            risk_level (str): Risk level ('low', 'medium', 'high')
        """
        self.strategy = strategy
        self.broker = create_broker(broker_type)
        self.risk_level = risk_level
        self.data_collector = MarketDataCollector()
        self.running = False
        self.thread = None
        self.last_check_time = None
        self.sentiment_window = sentiment_window
        self.news_collector = NewsDataCollector()
        self.data_cache = {}  # Cache for historical data
        
        # Set up risk parameters based on risk level
        self._setup_risk_parameters()
        
        # Create logs directory
        self.logs_dir = os.path.join(root_dir, 'logs', 'trading')
        os.makedirs(self.logs_dir, exist_ok=True)
        
        # Initialize risk metrics calculator
        self.strategy.risk_metrics = RiskMetrics()
        
        # Start sentiment monitoring thread
        self.sentiment_thread = threading.Thread(target=self._monitor_sentiment)
        self.sentiment_thread.daemon = True
        self.sentiment_thread.start()
        self.sentiment_analyzer = sentiment_analyzer
    
    def _setup_risk_parameters(self):
        """Set up risk parameters based on risk level."""
        base_risk = config.RISK
        
        if self.risk_level == 'low':
            self.max_position_size = base_risk['max_position_size'] * 0.5
            self.max_portfolio_risk = base_risk['max_portfolio_risk'] * 0.5
            self.stop_loss_pct = base_risk['stop_loss_pct'] * 1.5
            self.take_profit_pct = base_risk['take_profit_pct'] * 0.7
            self.max_open_positions = int(base_risk['max_open_positions'] * 0.5)
            self.volatility_pause_threshold = base_risk['volatility_pause_threshold'] * 0.8
        
        elif self.risk_level == 'medium':
            self.max_position_size = base_risk['max_position_size']
            self.max_portfolio_risk = base_risk['max_portfolio_risk']
            self.stop_loss_pct = base_risk['stop_loss_pct']
            self.take_profit_pct = base_risk['take_profit_pct']
            self.max_open_positions = base_risk['max_open_positions']
            self.volatility_pause_threshold = base_risk['volatility_pause_threshold']
        
        elif self.risk_level == 'high':
            self.max_position_size = base_risk['max_position_size'] * 1.5
            self.max_portfolio_risk = base_risk['max_portfolio_risk'] * 1.5
            self.stop_loss_pct = base_risk['stop_loss_pct'] * 0.7
            self.take_profit_pct = base_risk['take_profit_pct'] * 1.5
            self.max_open_positions = int(base_risk['max_open_positions'] * 1.5)
            self.volatility_pause_threshold = base_risk['volatility_pause_threshold'] * 1.2
        
        else:
            logger.warning(f"Unknown risk level: {self.risk_level}, using 'medium'")
            self.risk_level = 'medium'
            self._setup_risk_parameters()
    
    def run(self, symbols, interval='1d'):
        """
        Run live trading.

        Args:
            symbols (list): List of ticker symbols to trade
            interval (str, optional): Data interval (e.g., '1d', '1h')
        """
        if not isinstance(symbols, list):
            symbols = [symbols]

        # Connect to broker
        if not self.broker.connect():
            logger.error("Failed to connect to broker")
            return

        # Set up the strategy
        self.strategy.update_positions(self.broker.get_positions())

        # Set interval and loop frequency
        self.symbols = symbols
        self.interval = interval

        # Set loop interval based on trading interval
        if self.interval == '1d':
            self.loop_interval = 3600  # 1 hour
        elif self.interval == '1h':
            self.loop_interval = 300   # 5 minutes
        elif self.interval == '2m':
            self.loop_interval = 120   # 2 minutes
        elif self.interval in ['15m', '30m']:
            self.loop_interval = 60    # 1 minute
        else:  # 1m, 5m, etc.
            self.loop_interval = 10    # 10 seconds

        # Start trading loop in a separate thread
        self.running = True
        self.thread = threading.Thread(target=self._trading_loop)
        self.thread.daemon = True
        self.thread.start()

        logger.info(f"Started live trading for {len(symbols)} symbols with {self.strategy.name} strategy")

        # Wait for the thread to exit
        try:
            while self.running and self.thread.is_alive():
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Received keyboard interrupt, stopping trading")
            self.stop()

    def _trading_loop(self):
        logger.info("🔁 Starting trading loop")
        
        # Preload models for all symbols
        for symbol in self.symbols:
            logger.info(f"Preloading model for {symbol}")
            if not self.strategy._load_model(symbol):
                logger.error(f"Failed to preload model for {symbol}")
        
        while self.running:
            loop_start = time.time()
            logger.info("=== NEW TRADING CYCLE ===")

            try:
                symbols = self.symbols
                logger.info(f"Processing symbols: {', '.join(symbols)}")

                # 1. Check if market is open
                if not self._is_market_open():
                    logger.info("Market is closed. Skipping trading cycle.")
                    time.sleep(self.loop_interval)
                    continue

                # 2. Get current prices
                logger.debug("Fetching live prices...")
                prices = self.data_collector.get_live_prices(symbols)
                logger.info(f"Live prices: {prices}")
                self.broker.update_prices(prices)
                
                # 3. Get historical data - optimized with caching
                logger.debug("Fetching historical data...")
                def fetch(symbol):
                    logger.debug(f"Fetching data for {symbol}")
                    
                    # Use cached data if available
                    if symbol in self.data_cache:
                        cached_data = self.data_cache[symbol]
                        last_timestamp = cached_data.index.max()
                        
                        # Get only new data since last cache
                        new_data = self.data_collector.get_live_data(
                            symbol, 
                            start_date=last_timestamp + timedelta(minutes=1)
                        )
                        
                        if new_data is not None and not new_data.empty:
                            # Combine with cached data
                            data = pd.concat([cached_data, new_data])
                            data = data[~data.index.duplicated(keep='last')]
                        else:
                            data = cached_data
                    else:
                        # Get initial data
                        data = self.data_collector.get_live_data(symbol)
                    
                    # Cache the data for next iteration
                    if data is not None and not data.empty:
                        self.data_cache[symbol] = data
                        logger.debug(f"Got {len(data)} rows for {symbol} (cached)")
                    else:
                        logger.warning(f"No data returned for {symbol}")
                    
                    return symbol, data
                    
                with ThreadPoolExecutor(max_workers=5) as executor:
                    data_result = dict(executor.map(fetch, symbols))
                    
                logger.info(f"✅ Data fetched for {len(data_result)} symbols in {time.time() - loop_start:.2f}s")

                # Filter only valid data
                valid_data = {s: d for s, d in data_result.items() if d is not None and not d.empty}
                missing_symbols = set(symbols) - set(valid_data.keys())
                if missing_symbols:
                    logger.warning(f"Missing data for: {', '.join(missing_symbols)}")
                logger.info(f"Valid data for {len(valid_data)}/{len(symbols)} symbols")

                # Generate signals
                signal_start = time.time()
                logger.debug("Generating trading signals...")
                
                # Only process the most recent data for indicators
                processed_data = {}
                for symbol, df in valid_data.items():
                    # Only use the last 200 bars for efficiency
                    recent_data = df.tail(200).copy()
                    
                    tech_analyzer = TechnicalAnalyzer(recent_data)
                    df_with_indicators = tech_analyzer.calculate_indicators()
                    processed_data[symbol] = df_with_indicators
                
                signals = self.strategy.generate_signals(processed_data)
                
                if not signals or all(len(v) == 0 for v in signals.values()):
                    logger.info("No signal generated in this cycle.")
                    # Skip further processing if no signals
                    elapsed = time.time() - loop_start
                    sleep_time = max(0, self.loop_interval - elapsed)
                    logger.info(f"⏳ Cycle completed in {elapsed:.2f}s. Sleeping for {sleep_time:.2f}s\n")
                    time.sleep(sleep_time)
                    continue
                
                # Log signal details
                signal_counts = {k: len(v) if isinstance(v, pd.DataFrame) else 1 for k, v in signals.items()}
                logger.info(f"✅ Signals generated in {time.time() - signal_start:.2f}s")
                logger.info(f"Signal summary: {signal_counts}")

                # Extract prices
                prices = {}
                for s, d in processed_data.items():
                    try:
                        prices[s] = float(d['close'].iloc[-1])
                    except Exception as e:
                        logger.error(f"Price extraction failed for {s}: {e}")
                        prices[s] = 0.0
                logger.info(f"Extracted prices: {prices}")

                # Sentiment scores (optional) - run in parallel
                sentiment_start = time.time()
                sentiment_data = {}
                if self.news_collector:
                    logger.debug("Fetching sentiment data...")
                    
                    def fetch_sentiment(symbol):
                        try:
                            return symbol, self.news_collector.get_recent_sentiment(symbol, self.sentiment_window)
                        except Exception as e:
                            logger.error(f"Sentiment failed for {symbol}: {e}")
                            return symbol, 0.0
                    
                    with ThreadPoolExecutor(max_workers=5) as executor:
                        results = executor.map(fetch_sentiment, symbols)
                        for symbol, sentiment in results:
                            sentiment_data[symbol] = sentiment
                
                logger.info(f"✅ Sentiment analysis done in {time.time() - sentiment_start:.2f}s")

                # Account snapshot
                account = self.broker.get_account_info()
                logger.info(f"Account snapshot - Balance: ${account['balance']:.2f}, Equity: ${account['equity']:.2f}")

                # Execute signals
                exec_start = time.time()
                logger.debug("Executing signals...")
                executed_orders = self.strategy.execute_signals(
                    signals=signals,
                    prices=prices,
                    account=account,
                    sentiment_data=sentiment_data
                )
                logger.info(f"✅ Executed {len(executed_orders)} orders in {time.time() - exec_start:.2f}s")

                # Place orders
                if executed_orders:
                    logger.info(f"Placing {len(executed_orders)} orders...")
                    for order in executed_orders:
                        try:
                            logger.info(f"Placing order: {order}")
                            result = self.broker.place_order(
                                symbol=order['symbol'],
                                qty=order['quantity'],
                                side=order['side'],
                                order_type='market',
                                time_in_force='day'
                            )
                            if result:
                                logger.info(f"Order successful: {result}")
                            else:
                                logger.error("Order placement failed")
                        except Exception as e:
                            logger.error(f"Order placement error: {e}")
                else:
                    logger.info("No orders to place")

                # Save trading log
                self._save_trading_log()

            except Exception as e:
                logger.error(f"❌ CRITICAL ERROR in trading loop: {e}", exc_info=True)
                logger.info("Waiting 10 seconds before retrying...")
                time.sleep(10)

            # Delay for next loop
            elapsed = time.time() - loop_start
            sleep_time = max(0, self.loop_interval - elapsed)
            logger.info(f"⏳ Cycle completed in {elapsed:.2f}s. Sleeping for {sleep_time:.2f}s\n")
            time.sleep(sleep_time)

    def _monitor_sentiment(self):
        """Continuously monitor sentiment scores."""
        while self.running:
            for symbol in self.symbols:
                try:
                    sentiment = self.news_collector.get_recent_sentiment(symbol, '10m')
                    if abs(sentiment) > 0.7:  # Extreme sentiment
                        self.alert(f"Extreme sentiment for {symbol}: {sentiment}")
                        # Consider early exit for negative sentiment
                        if sentiment < -0.7 and self._has_position(symbol):
                            self._consider_early_exit(symbol)
                except Exception as e:
                    logger.error(f"Error monitoring sentiment for {symbol}: {e}")
            time.sleep(300)  # Check every 5 minutes
    
    def _has_position(self, symbol):
        """Check if we have a position for the given symbol."""
        positions = self.broker.get_positions()
        return symbol in positions and positions[symbol]['quantity'] > 0
    
    def _consider_early_exit(self, symbol):
        """Consider early exit for a position due to negative sentiment."""
        logger.warning(f"Considering early exit for {symbol} due to extreme negative sentiment")
        positions = self.broker.get_positions()
        if symbol in positions:
            position = positions[symbol]
            price = self.broker.get_current_price(symbol)
            if price is not None:
                # Place sell order at market price
                order = self.broker.place_order(
                    symbol=symbol,
                    quantity=position['quantity'],
                    side='sell',
                    price=price
                )
                if order:
                    logger.info(f"Executed early exit for {symbol}: {order}")
    
    def alert(self, message):
        """Send alert for critical events."""
        logger.critical(message)
        # Implement email/SMS alerts here
    
    def _is_market_open(self):
        """
        Check if the market is open.
        
        Returns:
            bool: True if market is open, False otherwise
        """
        # Get current time (in local timezone)
        now = datetime.now()
        
        # Check if it's a weekday (0 = Monday, 6 = Sunday)
        if now.weekday() >= 5:  # Saturday or Sunday
            return False
        
        # Get market hours from config
        market_hours = config.TRADING.get('market_hours', {})
        market_start = market_hours.get('start', '09:30')
        market_end = market_hours.get('end', '16:00')
        
        # Parse market hours
        start_hour, start_minute = map(int, market_start.split(':'))
        end_hour, end_minute = map(int, market_end.split(':'))
        
        # Create datetime objects for market open and close
        market_open = now.replace(hour=start_hour, minute=start_minute, second=0, microsecond=0)
        market_close = now.replace(hour=end_hour, minute=end_minute, second=0, microsecond=0)
        
        # Check if current time is within market hours
        return market_open <= now <= market_close
    
    def _get_historical_data(self):
        """
        Get historical data for the symbols.
        
        Returns:
            dict: Dictionary mapping symbols to DataFrames with historical data
        """
        # Determine period based on interval
        if self.interval == '1d':
            period = '1y'
        elif self.interval == '1h':
            period = '1mo'
        elif self.interval in ['15m', '30m']:
            period = '5d'
        elif self.interval in ['1m', '2m', '5m']:
            period = '1d'
        else:
            period = '1mo'
        
        # Get data
        data = self.data_collector.collect_historical_data(self.symbols, period, self.interval)
        
        # Process data
        processed_data = {}
        for symbol, df in data.items():
            if df is None or df.empty:
                logger.warning(f"No data available for {symbol}")
                continue
            
            # Add technical indicators
            tech_analyzer = TechnicalAnalyzer(df)
            df_with_indicators = tech_analyzer.calculate_indicators()
            
            processed_data[symbol] = df_with_indicators
        
        return processed_data
    
    def _check_volatility(self, data):
        """
        Check if market volatility is above threshold.
        
        Args:
            data (dict): Dictionary mapping symbols to DataFrames with market data
            
        Returns:
            bool: True if volatility is above threshold, False otherwise
        """
        for symbol, df in data.items():
            # Check if volatility data is available
            if 'volatility_10d' in df.columns:
                volatility = df['volatility_10d'].iloc[-1]
                
                # Convert annualized volatility to daily
                daily_volatility = volatility / np.sqrt(252)
                
                if daily_volatility > self.volatility_pause_threshold:
                    logger.warning(f"High volatility for {symbol}: {daily_volatility:.2%}")
                    return True
            
            # Check if ATR data is available
            elif 'atr_14' in df.columns and 'close' in df.columns:
                atr = df['atr_14'].iloc[-1]
                close = df['close'].iloc[-1]
                
                # Calculate ATR as percentage of price
                atr_pct = atr / close
                
                if atr_pct > self.volatility_pause_threshold:
                    logger.warning(f"High ATR for {symbol}: {atr_pct:.2%}")
                    return True
        
        return False
    
    def _check_risk_limits(self):
        """
        Check if risk limits are exceeded.
        
        Returns:
            bool: True if risk limits are not exceeded, False otherwise
        """
        # Get account info
        account_info = self.broker.get_account_info()
        equity = account_info['equity']
        
        # Get positions
        positions = self.broker.get_positions()
        
        # Check number of open positions
        if len(positions) >= self.max_open_positions:
            logger.warning(f"Maximum number of open positions reached: {len(positions)}/{self.max_open_positions}")
            return False
        
        # Check portfolio risk
        portfolio_value = sum(pos['market_value'] for pos in positions.values())
        portfolio_risk = portfolio_value / equity
        
        if portfolio_risk > self.max_portfolio_risk:
            logger.warning(f"Portfolio risk exceeded: {portfolio_risk:.2%} > {self.max_portfolio_risk:.2%}")
            return False
        
        return True
    
    def _save_trading_log(self):
        """Save trading log."""
        # Get current date
        today = datetime.now().strftime('%Y-%m-%d')
        
        # Create log file path
        log_file = os.path.join(self.logs_dir, f"trading_log_{today}.json")
        
        # Get account info
        account_info = self.broker.get_account_info()
        
        # Get positions
        positions = self.broker.get_positions()
        
        # Get orders
        orders = self.broker.get_orders()
        
        # Create log data
        log_data = {
            'timestamp': datetime.now().isoformat(),
            'strategy': self.strategy.name,
            'risk_level': self.risk_level,
            'account_info': account_info,
            'positions': positions,
            'orders': orders
        }
        
        # Load existing log if it exists
        if os.path.exists(log_file):
            try:
                with open(log_file, 'r') as f:
                    log = json.load(f)
            except:
                log = {'entries': []}
        else:
            log = {'entries': []}
        
        # Add new entry
        log['entries'].append(log_data)
        
        # Save log
        with open(log_file, 'w') as f:
            json.dump(log, f, indent=4)
    
    def stop(self):
        """Stop live trading."""
        self.running = False
        
        if self.thread is not None:
            self.thread.join(timeout=10)
        
        logger.info("Stopped live trading")


if __name__ == "__main__":
    from src.strategy.ml_strategy import MLStrategy
    
    # Initialize strategy with desired model types
    strategy = MLStrategy(
        model_types=['linear'],
        threshold=0.015,
        stop_loss=0.02,
        take_profit=0.04,
        sentiment_threshold=0.3,
        sentiment_weight=0.25
    )

    # Train models for each symbol before trading
    symbols = ['AAPL', 'MSFT']
    print("Training ensemble models...")
    training_results = strategy.train_models(
        symbols=symbols,
        period='10y',
        interval='1d'
    )
    for symbol, info in training_results.items():
        print(f"[TRAINED] {symbol}:", info.get('metrics', info))
    print("Training complete")

    # Initialize live trader with strategy
    trader = LiveTrader(
        strategy=strategy,
        broker_type='paper_trading',  # or 'live' when ready
        risk_level='medium'
    )

    # Launch trading loop
    print("Starting live trading...")
    trader.run(
        symbols=symbols,
        interval='2m'  # 1-hour resolution live trading
    )