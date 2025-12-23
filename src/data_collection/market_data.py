"""
Market data collection module.

This module is responsible for fetching historical and real-time market data
from various sources like Yahoo Finance, Alpha Vantage, and Finnhub.
"""

import os
import sys
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np
import yfinance as yf
from alpha_vantage.timeseries import TimeSeries
import finnhub

# Set up paths
root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(root_dir))

try:
    import config
    from src.utils.logger import get_logger
except ImportError:
    # If config not found, use default values
    from ..utils.logger import get_logger
    config = {'API_KEYS': {'alpha_vantage': '', 'finnhub': ''}}

logger = get_logger(__name__)


class MarketDataCollector:
    """Class for collecting market data from various sources."""
    
    def __init__(self):
        """Initialize the MarketDataCollector with API clients."""
        self.data_dir = os.path.join(root_dir, 'data')
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Initialize API clients
        self._init_api_clients()
    
    def _init_api_clients(self):
        """Initialize API clients for different data sources."""
        # Yahoo Finance doesn't need API key
        
        # Alpha Vantage
        try:
            if config.API_KEYS['alpha_vantage']:
                self.alpha_vantage = TimeSeries(key=config.API_KEYS['alpha_vantage'])
            else:
                self.alpha_vantage = None
                logger.warning("Alpha Vantage API key not provided")
        except Exception as e:
            logger.error(f"Error initializing Alpha Vantage client: {e}")
            self.alpha_vantage = None
        
        # Finnhub
        try:
            if config.API_KEYS['finnhub']:
                self.finnhub_client = finnhub.Client(api_key=config.API_KEYS['finnhub'])
            else:
                self.finnhub_client = None
                logger.warning("Finnhub API key not provided")
        except Exception as e:
            logger.error(f"Error initializing Finnhub client: {e}")
            self.finnhub_client = None
    
    def collect_historical_data(self, symbols, period='10y', interval='1d', source='yahoo'):
        """
        Collect historical market data for given symbols.
        
        Args:
            symbols (list): List of ticker symbols
            period (str): Period to collect data for (e.g., '2y', '5y')
            interval (str): Data interval (e.g., '1d', '1h')
            source (str): Data source ('yahoo', 'alpha_vantage', 'finnhub')
            
        Returns:
            dict: Dictionary mapping symbols to DataFrames with historical data
        """
        if not isinstance(symbols, list):
            symbols = [symbols]
        
        logger.info(f"Collecting historical data for {len(symbols)} symbols: {', '.join(symbols)}")
        
        data = {}
        
        # Collect data from the specified source
        if source == 'yahoo':
            data = self._collect_from_yahoo(symbols, period, interval)
        elif source == 'alpha_vantage':
            data = self._collect_from_alpha_vantage(symbols, interval)
        elif source == 'finnhub':
            data = self._collect_from_finnhub(symbols, period, interval)
        else:
            logger.error(f"Unsupported data source: {source}")
            return {}
        
        # Save data to files
        for symbol, df in data.items():
            if df is not None and not df.empty:
                filepath = os.path.join(self.data_dir, f"{symbol}_{interval}_{source}.csv")
                df.to_csv(filepath)
                logger.info(f"Saved data for {symbol} to {filepath}")
        
        return data
    
    def get_live_price(self, symbol):
        """Fetch the most recent live price using yfinance."""
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="1d", interval="1m")
            if hist.empty:
                return None
            return float(hist['Close'].iloc[-1])
        except Exception as e:
            logger.error(f"Error fetching live price for {symbol}: {e}")
            return None
    
    def get_live_prices(self, symbols):
        """Get batch live prices for multiple symbols"""
        prices = {}
        try:
            # Try to fetch all prices at once
            tickers = yf.Tickers(" ".join(symbols))
            hist = tickers.history(period="1d", interval="1m", group_by='ticker')
            
            for symbol in symbols:
                if symbol in hist:
                    df = hist[symbol]
                    if not df.empty:
                        prices[symbol] = float(df['Close'].iloc[-1])
                    else:
                        # Fallback to individual fetch
                        prices[symbol] = self.get_live_price(symbol) or 0.0
                else:
                    prices[symbol] = self.get_live_price(symbol) or 0.0
        except Exception as e:
            logger.error(f"Batch price fetch failed: {e}, falling back to individual")
            for symbol in symbols:
                prices[symbol] = self.get_live_price(symbol) or 0.0
        return prices

    def _collect_from_yahoo(self, symbols, period, interval):
        """Collect data from Yahoo Finance with enhanced handling."""
        data = {}
        
        for symbol in symbols:
            try:
                logger.debug(f"Fetching data for {symbol} from Yahoo Finance")
                ticker = yf.Ticker(symbol)
                
                # Fetch with actions to get dividends/splits
                df = ticker.history(
                    period=period, 
                    interval=interval,
                    actions=True  # Ensure dividends/splits are included
                )
                
                if df.empty:
                    logger.warning(f"No data returned for {symbol}")
                    data[symbol] = None
                    continue
                
                # Reset index to make date/datetime a column
                df = df.reset_index()
                
                # Rename columns to our standard names
                rename_map = {
                    'Date': 'timestamp',
                    'Datetime': 'timestamp',
                    'Open': 'open',
                    'High': 'high',
                    'Low': 'low',
                    'Close': 'close',
                    'Volume': 'volume',
                    'Dividends': 'dividends',
                    'Stock Splits': 'splits'
                }
                
                # Apply renaming
                df = df.rename(columns=rename_map)
                
                # Add any missing standard columns with default values
                standard_columns = ['open', 'high', 'low', 'close', 'volume', 'dividends', 'splits']
                for col in standard_columns:
                    if col not in df.columns:
                        df[col] = 0.0
                        logger.warning(f"Added missing column {col} with default values")
                
                # Convert column names to lowercase
                df.columns = [col.lower() for col in df.columns]
                
                # Add symbol column
                df['symbol'] = symbol
                
                # Set index to timestamp
                if 'timestamp' in df.columns:
                    df.set_index('timestamp', inplace=True)
                
                data[symbol] = df
                logger.info(f"Successfully fetched data for {symbol} ({len(df)} rows)")
            
            except Exception as e:
                logger.error(f"Error fetching data for {symbol} from Yahoo Finance: {e}")
                data[symbol] = None
        
        return data

    
    def _collect_from_alpha_vantage(self, symbols, interval):
        """Collect data from Alpha Vantage."""
        if self.alpha_vantage is None:
            logger.error("Alpha Vantage client not initialized")
            return {symbol: None for symbol in symbols}
        
        data = {}
        
        # Map interval to Alpha Vantage interval
        av_interval_map = {
            '1m': '1min',
            '5m': '5min',
            '15m': '15min',
            '30m': '30min',
            '1h': '60min',
            '1d': 'daily',
            '1wk': 'weekly',
            '1mo': 'monthly'
        }
        
        av_interval = av_interval_map.get(interval, 'daily')
        
        for symbol in symbols:
            try:
                logger.debug(f"Fetching data for {symbol} from Alpha Vantage")
                
                # Select the right function based on interval
                if av_interval in ['1min', '5min', '15min', '30min', '60min']:
                    # Intraday data
                    av_data, meta_data = self.alpha_vantage.get_intraday(
                        symbol=symbol, interval=av_interval, outputsize='full'
                    )
                elif av_interval == 'daily':
                    av_data, meta_data = self.alpha_vantage.get_daily(
                        symbol=symbol, outputsize='full'
                    )
                elif av_interval == 'weekly':
                    av_data, meta_data = self.alpha_vantage.get_weekly(symbol=symbol)
                elif av_interval == 'monthly':
                    av_data, meta_data = self.alpha_vantage.get_monthly(symbol=symbol)
                else:
                    logger.error(f"Unsupported interval for Alpha Vantage: {interval}")
                    data[symbol] = None
                    continue
                
                # Convert to DataFrame
                df = pd.DataFrame.from_dict(av_data, orient='index')
                
                if df.empty:
                    logger.warning(f"No data returned for {symbol}")
                    data[symbol] = None
                else:
                    # Process data
                    df.index = pd.to_datetime(df.index)
                    df.columns = ['open', 'high', 'low', 'close', 'volume']
                    
                    # Add symbol column
                    df['symbol'] = symbol
                    
                    data[symbol] = df
                    logger.info(f"Successfully fetched data for {symbol} ({len(df)} rows)")
            
            except Exception as e:
                logger.error(f"Error fetching data for {symbol} from Alpha Vantage: {e}")
                data[symbol] = None
        
        return data
    
    def _collect_from_finnhub(self, symbols, period, interval):
        """Collect data from Finnhub."""
        if self.finnhub_client is None:
            logger.error("Finnhub client not initialized")
            return {symbol: None for symbol in symbols}
        
        data = {}
        
        # Calculate start and end time
        end_date = datetime.now()
        
        # Parse period to get start date
        if period.endswith('d'):
            days = int(period[:-1])
            start_date = end_date - timedelta(days=days)
        elif period.endswith('w'):
            weeks = int(period[:-1])
            start_date = end_date - timedelta(weeks=weeks)
        elif period.endswith('mo'):
            months = int(period[:-2])
            start_date = end_date - timedelta(days=months*30)  # Approximate
        elif period.endswith('y'):
            years = int(period[:-1])
            start_date = end_date - timedelta(days=years*365)  # Approximate
        else:
            # Default to 2 years
            start_date = end_date - timedelta(days=2*365)
        
        # Convert to Unix timestamp
        start_timestamp = int(start_date.timestamp())
        end_timestamp = int(end_date.timestamp())
        
        # Map interval to Finnhub resolution
        fh_interval_map = {
            '1m': '1',
            '5m': '5',
            '15m': '15',
            '30m': '30',
            '1h': '60',
            '1d': 'D',
            '1wk': 'W',
            '1mo': 'M'
        }
        
        fh_interval = fh_interval_map.get(interval, 'D')
        
        for symbol in symbols:
            try:
                logger.debug(f"Fetching data for {symbol} from Finnhub")
                
                # Fetch stock candles
                fh_data = self.finnhub_client.stock_candles(
                    symbol=symbol,
                    resolution=fh_interval,
                    _from=start_timestamp,
                    to=end_timestamp
                )
                
                if fh_data['s'] == 'no_data':
                    logger.warning(f"No data returned for {symbol}")
                    data[symbol] = None
                else:
                    # Convert to DataFrame
                    df = pd.DataFrame({
                        'timestamp': pd.to_datetime(fh_data['t'], unit='s'),
                        'open': fh_data['o'],
                        'high': fh_data['h'],
                        'low': fh_data['l'],
                        'close': fh_data['c'],
                        'volume': fh_data['v']
                    })
                    
                    # Set index
                    df.set_index('timestamp', inplace=True)
                    
                    # Add symbol column
                    df['symbol'] = symbol
                    
                    data[symbol] = df
                    logger.info(f"Successfully fetched data for {symbol} ({len(df)} rows)")
            
            except Exception as e:
                logger.error(f"Error fetching data for {symbol} from Finnhub: {e}")
                data[symbol] = None
        
        return data
    
    def get_real_time_data(self, symbols, source='yahoo'):
        """
        Get real-time market data for given symbols.
        
        Args:
            symbols (list): List of ticker symbols
            source (str): Data source ('yahoo', 'alpha_vantage', 'finnhub')
            
        Returns:
            dict: Dictionary mapping symbols to DataFrames with real-time data
        """
        if not isinstance(symbols, list):
            symbols = [symbols]
        
        logger.info(f"Getting real-time data for {len(symbols)} symbols")
        
        data = {}
        
        # Get data from the specified source
        if source == 'yahoo':
            # Yahoo Finance doesn't have true real-time data API, use latest day
            for symbol in symbols:
                try:
                    ticker = yf.Ticker(symbol)
                    # Get the latest data
                    df = ticker.history(period='1d', interval='1m')
                    if not df.empty:
                        data[symbol] = df.iloc[-1].to_dict()
                    else:
                        data[symbol] = None
                except Exception as e:
                    logger.error(f"Error getting real-time data for {symbol} from Yahoo Finance: {e}")
                    data[symbol] = None
        
        elif source == 'finnhub' and self.finnhub_client is not None:
            # Finnhub has real-time quote data
            for symbol in symbols:
                try:
                    quote = self.finnhub_client.quote(symbol)
                    data[symbol] = quote
                except Exception as e:
                    logger.error(f"Error getting real-time data for {symbol} from Finnhub: {e}")
                    data[symbol] = None
        
        else:
            logger.error(f"Unsupported data source for real-time data: {source}")
            return {symbol: None for symbol in symbols}
        
        return data
    
    def download_earnings_calendar(self, start_date=None, end_date=None):
        """
        Download earnings calendar for a date range.
        
        Args:
            start_date (str): Start date in 'YYYY-MM-DD' format
            end_date (str): End date in 'YYYY-MM-DD' format
            
        Returns:
            pd.DataFrame: DataFrame with earnings calendar data
        """
        if self.finnhub_client is None:
            logger.error("Finnhub client not initialized")
            return None
        
        if start_date is None:
            start_date = datetime.now().strftime('%Y-%m-%d')
        if end_date is None:
            end_date = (datetime.now() + timedelta(days=30)).strftime('%Y-%m-%d')
        
        try:
            logger.info(f"Downloading earnings calendar from {start_date} to {end_date}")
            earnings = self.finnhub_client.earnings_calendar(
                _from=start_date,
                to=end_date
            )
            
            if not earnings['earningsCalendar']:
                logger.warning("No earnings calendar data returned")
                return None
            
            df = pd.DataFrame(earnings['earningsCalendar'])
            
            # Save to file
            filepath = os.path.join(self.data_dir, f"earnings_calendar_{start_date}_to_{end_date}.csv")
            df.to_csv(filepath, index=False)
            logger.info(f"Saved earnings calendar to {filepath}")
            
            return df
        
        except Exception as e:
            logger.error(f"Error downloading earnings calendar: {e}")
            return None
    
    def collect_crypto_data(self, symbols, vs_currency='USD', period='2y', interval='1d', source='yahoo'):
        """
        Collect historical cryptocurrency data for given symbols.
        
        Args:
            symbols (list): List of cryptocurrency symbols (e.g., ['BTC', 'ETH'])
            vs_currency (str): Currency to compare against (default 'USD')
            period (str): Period to collect data for (e.g., '2y', '5y')
            interval (str): Data interval (e.g., '1d', '1h')
            source (str): Data source ('yahoo', 'alpha_vantage', 'finnhub')
            
        Returns:
            dict: Dictionary mapping symbols to DataFrames with historical data
        """
        if not isinstance(symbols, list):
            symbols = [symbols]
        
        logger.info(f"Collecting crypto data for {len(symbols)} symbols: {', '.join(symbols)}")
        
        data = {}
        
        # Collect data from the specified source
        if source == 'yahoo':
            # Format symbols as BTC-USD, ETH-USD, etc.
            formatted_symbols = [f"{symbol}-{vs_currency}" for symbol in symbols]
            data = self._collect_from_yahoo(formatted_symbols, period, interval)
            
            # Map back to original symbols
            data = {symbol: data.get(f"{symbol}-{vs_currency}", None) 
                    for symbol in symbols}
                    
        elif source == 'alpha_vantage':
            data = self._collect_crypto_from_alpha_vantage(symbols, vs_currency, interval)
        elif source == 'finnhub':
            data = self._collect_crypto_from_finnhub(symbols, vs_currency, period, interval)
        else:
            logger.error(f"Unsupported data source for crypto: {source}")
            return {}
        
        # Save data to files
        for symbol, df in data.items():
            if df is not None and not df.empty:
                filepath = os.path.join(self.data_dir, f"CRYPTO_{symbol}_{vs_currency}_{interval}_{source}.csv")
                df.to_csv(filepath)
                logger.info(f"Saved crypto data for {symbol} to {filepath}")
        
        return data

    def _collect_crypto_from_alpha_vantage(self, symbols, vs_currency, interval):
        """Collect crypto data from Alpha Vantage."""
        if self.alpha_vantage is None:
            logger.error("Alpha Vantage client not initialized")
            return {symbol: None for symbol in symbols}
        
        data = {}
        
        # Map interval to Alpha Vantage interval
        av_interval_map = {
            '1m': '1min',
            '5m': '5min',
            '15m': '15min',
            '30m': '30min',
            '1h': '60min',
            '1d': 'daily',
            '1wk': 'weekly',
            '1mo': 'monthly'
        }
        
        av_interval = av_interval_map.get(interval, 'daily')
        
        for symbol in symbols:
            try:
                logger.debug(f"Fetching crypto data for {symbol} from Alpha Vantage")
                
                # Get digital currency data
                if av_interval in ['1min', '5min', '15min', '30min', '60min']:
                    # CORRECTED: Use av_interval instead of undefined av_currency
                    av_data, meta_data = self.alpha_vantage.get_digital_currency_intraday(
                        symbol=symbol, market=vs_currency, interval=av_interval
                    )
                elif av_interval == 'daily':
                    av_data, meta_data = self.alpha_vantage.get_digital_currency_daily(
                        symbol=symbol, market=vs_currency
                    )
                elif av_interval == 'weekly':
                    av_data, meta_data = self.alpha_vantage.get_digital_currency_weekly(
                        symbol=symbol, market=vs_currency
                    )
                elif av_interval == 'monthly':
                    av_data, meta_data = self.alpha_vantage.get_digital_currency_monthly(
                        symbol=symbol, market=vs_currency
                    )
                else:
                    logger.error(f"Unsupported interval for crypto: {interval}")
                    data[symbol] = None
                    continue
                
                # Convert to DataFrame
                df = pd.DataFrame.from_dict(av_data, orient='index')
                
                if df.empty:
                    logger.warning(f"No crypto data returned for {symbol}")
                    data[symbol] = None
                else:
                    # Process data - Alpha Vantage returns separate columns for USD and crypto values
                    # We'll focus on the USD values
                    usd_columns = [col for col in df.columns if 'USD' in col]
                    
                    if not usd_columns:
                        logger.warning(f"No USD data found for {symbol}")
                        data[symbol] = None
                        continue
                    
                    # Create a new DataFrame with standardized columns
                    processed_df = pd.DataFrame()
                    processed_df['open'] = df[f'1a. open (USD)']
                    processed_df['high'] = df[f'2a. high (USD)']
                    processed_df['low'] = df[f'3a. low (USD)']
                    processed_df['close'] = df[f'4a. close (USD)']
                    
                    # Volume might be in crypto or USD, we'll use USD volume
                    if f'5. volume' in df.columns:
                        processed_df['volume'] = df[f'5. volume']
                    elif f'5. amount' in df.columns:
                        processed_df['volume'] = df[f'5. amount']
                    
                    processed_df.index = pd.to_datetime(df.index)
                    processed_df.index.name = 'timestamp'
                    
                    # Add symbol and currency columns
                    processed_df['symbol'] = symbol
                    processed_df['vs_currency'] = vs_currency
                    
                    data[symbol] = processed_df
                    logger.info(f"Successfully fetched crypto data for {symbol} ({len(df)} rows)")
            
            except Exception as e:
                logger.error(f"Error fetching crypto data for {symbol} from Alpha Vantage: {e}")
                data[symbol] = None
        
        return data

    def _collect_crypto_from_finnhub(self, symbols, vs_currency, period, interval):
        """Collect crypto data from Finnhub."""
        if self.finnhub_client is None:
            logger.error("Finnhub client not initialized")
            return {symbol: None for symbol in symbols}
        
        data = {}
        
        # Calculate start and end time
        end_date = datetime.now()
        
        # Parse period to get start date
        if period.endswith('d'):
            days = int(period[:-1])
            start_date = end_date - timedelta(days=days)
        elif period.endswith('w'):
            weeks = int(period[:-1])
            start_date = end_date - timedelta(weeks=weeks)
        elif period.endswith('mo'):
            months = int(period[:-2])
            start_date = end_date - timedelta(days=months*30)
        elif period.endswith('y'):
            years = int(period[:-1])
            start_date = end_date - timedelta(days=years*365)
        else:
            start_date = end_date - timedelta(days=2*365)
        
        # Convert to Unix timestamp
        start_timestamp = int(start_date.timestamp())
        end_timestamp = int(end_date.timestamp())
        
        # Map interval to Finnhub resolution
        fh_interval_map = {
            '1m': '1',
            '5m': '5',
            '15m': '15',
            '30m': '30',
            '1h': '60',
            '1d': 'D',
            '1wk': 'W',
            '1mo': 'M'
        }
        
        fh_interval = fh_interval_map.get(interval, 'D')
        
        for symbol in symbols:
            try:
                logger.debug(f"Fetching crypto data for {symbol} from Finnhub")
                
                # Fetch crypto candles
                # Format symbol as exchange:pair (e.g., 'BINANCE:BTCUSDT')
                # If no exchange is specified, use default 'BINANCE'
                if ':' not in symbol:
                    crypto_symbol = f'BINANCE:{symbol}{vs_currency}'
                else:
                    crypto_symbol = symbol
                
                fh_data = self.finnhub_client.crypto_candles(
                    symbol=crypto_symbol,
                    resolution=fh_interval,
                    _from=start_timestamp,
                    to=end_timestamp
                )
                
                if fh_data['s'] == 'no_data':
                    logger.warning(f"No crypto data returned for {crypto_symbol}")
                    data[symbol] = None
                else:
                    # Convert to DataFrame
                    df = pd.DataFrame({
                        'timestamp': pd.to_datetime(fh_data['t'], unit='s'),
                        'open': fh_data['o'],
                        'high': fh_data['h'],
                        'low': fh_data['l'],
                        'close': fh_data['c'],
                        'volume': fh_data['v']
                    })
                    
                    # Set index
                    df.set_index('timestamp', inplace=True)
                    
                    # Add symbol and currency columns
                    df['symbol'] = symbol
                    df['vs_currency'] = vs_currency
                    
                    data[symbol] = df
                    logger.info(f"Successfully fetched crypto data for {symbol} ({len(df)} rows)")
            
            except Exception as e:
                logger.error(f"Error fetching crypto data for {symbol} from Finnhub: {e}")
                data[symbol] = None
        
        return data

    def get_real_time_crypto_data(self, symbols, vs_currency='USD', source='yahoo'):
        """
        Get real-time cryptocurrency data for given symbols.
        
        Args:
            symbols (list): List of cryptocurrency symbols
            vs_currency (str): Currency to compare against (default 'USD')
            source (str): Data source ('yahoo', 'finnhub')
            
        Returns:
            dict: Dictionary mapping symbols to real-time data
        """
        if not isinstance(symbols, list):
            symbols = [symbols]
        
        logger.info(f"Getting real-time crypto data for {len(symbols)} symbols")
        
        data = {}
        
        # Get data from the specified source
        if source == 'yahoo':
            # Format symbols as BTC-USD, ETH-USD, etc.
            formatted_symbols = [f"{symbol}-{vs_currency}" for symbol in symbols]
            
            for symbol, formatted_symbol in zip(symbols, formatted_symbols):
                try:
                    ticker = yf.Ticker(formatted_symbol)
                    # Get the latest data
                    df = ticker.history(period='1d', interval='1m')
                    if not df.empty:
                        latest = df.iloc[-1].to_dict()
                        # Add symbol info
                        latest['symbol'] = symbol
                        latest['vs_currency'] = vs_currency
                        data[symbol] = latest
                    else:
                        data[symbol] = None
                except Exception as e:
                    logger.error(f"Error getting real-time crypto data for {symbol}: {e}")
                    data[symbol] = None
                    
        elif source == 'finnhub' and self.finnhub_client is not None:
            for symbol in symbols:
                try:
                    # Format symbol as exchange:pair (e.g., 'BINANCE:BTCUSDT')
                    if ':' not in symbol:
                        crypto_symbol = f'BINANCE:{symbol}{vs_currency}'
                    else:
                        crypto_symbol = symbol
                    
                    # Get real-time quote
                    quote = self.finnhub_client.quote(crypto_symbol)
                    if quote:
                        # Format in a similar way to our historical data
                        formatted_quote = {
                            'open': quote.get('o'),
                            'high': quote.get('h'),
                            'low': quote.get('l'),
                            'close': quote.get('c'),  # current price
                            'prev_close': quote.get('pc'),
                            'volume': quote.get('v'),
                            'symbol': symbol,
                            'vs_currency': vs_currency
                        }
                        data[symbol] = formatted_quote
                    else:
                        data[symbol] = None
                except Exception as e:
                    logger.error(f"Error getting real-time crypto data for {symbol}: {e}")
                    data[symbol] = None
        else:
            logger.error(f"Unsupported data source for real-time crypto data: {source}")
            return {symbol: None for symbol in symbols}
        
        return data

    def download_top_cryptos(self, vs_currency='USD', limit=10):
        """
        Download data for top cryptocurrencies by market cap.
        
        Args:
            vs_currency (str): Currency to compare against
            limit (int): Number of top cryptos to fetch
            
        Returns:
            dict: Dictionary of top cryptocurrencies data
        """
        try:
            # Get top cryptocurrencies from CoinGecko or similar
            # For simplicity, we'll use a predefined list
            top_symbols = ['BTC', 'ETH', 'BNB', 'XRP', 'ADA', 'DOGE', 'SOL', 'DOT', 'MATIC', 'AVAX']
            top_symbols = top_symbols[:limit]
            
            logger.info(f"Downloading data for top {limit} cryptos")
            return self.collect_crypto_data(top_symbols, vs_currency=vs_currency)
            
        except Exception as e:
            logger.error(f"Error downloading top cryptos: {e}")
            return {}

    def get_live_data(self, symbol, period='1d', interval='1m'):
        """
        Get live intraday data with fallback to last price.

        Args:
            symbol (str): Ticker symbol
            period (str): Period to fetch (default '1d')
            interval (str): Data interval (default '1m')

        Returns:
            pd.DataFrame: DataFrame with live or fallback data
        """
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                # Fallback to simple price fetch
                price = self.get_live_price(symbol) or 0.0
                fallback_df = pd.DataFrame({
                    'close': [price],
                    'open': [price],
                    'high': [price],
                    'low': [price],
                    'volume': [0],
                    'symbol': [symbol]
                }, index=[pd.Timestamp.now()])
                fallback_df.index.name = 'timestamp'
                return fallback_df

            # Format columns to match historical data
            df = df.reset_index()
            rename_map = {
                'Date': 'timestamp',
                'Datetime': 'timestamp',
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume'
            }
            df = df.rename(columns=rename_map)

            # Add symbol column
            df['symbol'] = symbol

            # Set timestamp as index
            if 'timestamp' in df.columns:
                df.set_index('timestamp', inplace=True)

            return df

        except Exception as e:
            logger.error(f"Error getting live data for {symbol}: {e}")
            price = self.get_live_price(symbol) or 0.0
            fallback_df = pd.DataFrame({
                'close': [price],
                'open': [price],
                'high': [price],
                'low': [price],
                'volume': [0],
                'symbol': [symbol]
            }, index=[pd.Timestamp.now()])
            fallback_df.index.name = 'timestamp'
            return fallback_df

def main():
    # Initialize the data collector
    collector = MarketDataCollector()
    
    # Test stock market data collection
    print("Testing stock market data collection...")
    stock_symbols = ['AAPL', 'MSFT', 'GOOG']
    stock_data = collector.collect_historical_data(stock_symbols, period='730d', interval='1h', source='yahoo')
    
    # Print stock data info
    for symbol, df in stock_data.items():
        if df is not None:
            print(f"\n{symbol} stock data:")
            print(f"  Rows: {len(df)}, Columns: {df.columns.tolist()}")
            print(f"  Date range: {df.index.min()} to {df.index.max()}")
            print(f"  Latest close price: {df['close'].iloc[-1] if 'close' in df.columns else 'N/A'}")
        else:
            print(f"\nNo data collected for {symbol}")
    
    # Test cryptocurrency data collection
    print("\n\nTesting cryptocurrency data collection...")
    crypto_symbols = ['BTC', 'ETH', 'DOGE']
    crypto_data = collector.collect_crypto_data(crypto_symbols, vs_currency='USD', period='10y', interval='1d', source='yahoo')
    
    # Print crypto data info
    for symbol, df in crypto_data.items():
        if df is not None:
            print(f"\n{symbol} cryptocurrency data:")
            print(f"  Rows: {len(df)}, Columns: {df.columns.tolist()}")
            print(f"  Date range: {df.index.min()} to {df.index.max()}")
            print(f"  Latest close price: {df['close'].iloc[-1] if 'close' in df.columns else 'N/A'}")
        else:
            print(f"\nNo data collected for {symbol}")
    
    # Test real-time crypto data
    print("\n\nTesting real-time cryptocurrency data...")
    realtime_crypto = collector.get_real_time_crypto_data(crypto_symbols[:2])  # Test first 2 symbols
    for symbol, data in realtime_crypto.items():
        if data is not None:
            print(f"\n{symbol} real-time data:")
            for k, v in data.items():
                print(f"  {k}: {v}")
        else:
            print(f"\nNo real-time data for {symbol}")
    
    # Check file system
    print("\n\nChecking saved files:")
    data_dir = os.path.join(Path(__file__).resolve().parent.parent.parent, 'data')
    saved_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    print(f"Found {len(saved_files)} CSV files in data directory:")
    
    # Print crypto files
    crypto_files = [f for f in saved_files if 'CRYPTO' in f]
    print(f"  {len(crypto_files)} crypto files:")
    for f in crypto_files[:3]:  # Print first 3 crypto files
        print(f"    - {f}")
    
    # Print stock files
    stock_files = [f for f in saved_files if 'CRYPTO' not in f]
    print(f"  {len(stock_files)} stock files:")
    for f in stock_files[:3]:  # Print first 3 stock files
        print(f"    - {f}")
    
    print("\nTest complete!")

if __name__ == "__main__":
    main()