"""
News data collection module.

This module is responsible for fetching financial news from various sources
and extracting sentiment for use in trading strategies.
"""

import os
import sys
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np
import requests
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob
import yfinance as yf
import finnhub
from src.utils.sentiment_db import SentimentDatabase

# Ensure NLTK data is downloaded
try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

# Set up paths
root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(root_dir))

try:
    import config
    from src.utils.logger import get_logger
except ImportError:
    # If config not found, use default values
    from ..utils.logger import get_logger
    config = {'API_KEYS': {'finnhub': '', 'newsapi': ''}}

logger = get_logger(__name__)


class NewsDataCollector:
    """Class for collecting news data from various sources."""
    
    def __init__(self):
        """Initialize the NewsDataCollector with API clients."""
        self.data_dir = os.path.join(root_dir, 'data', 'news')
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Initialize API clients
        self._init_api_clients()
        
        # Initialize sentiment analyzers
        self.vader = SentimentIntensityAnalyzer()
        self.sentiment_db = SentimentDatabase()
    
    def _init_api_clients(self):
        """Initialize API clients for different news sources."""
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
        
        # News API
        self.newsapi_key = config.API_KEYS.get('newsapi')
        if not self.newsapi_key:
            logger.warning("News API key not provided")
    
    def get_company_news(self, symbol, start_date=None, end_date=None, source='finnhub'):
        """
        Get company-specific news for a given symbol.
        
        Args:
            symbol (str): Ticker symbol
            start_date (str): Start date in 'YYYY-MM-DD' format
            end_date (str): End date in 'YYYY-MM-DD' format
            source (str): News source ('finnhub', 'newsapi', 'yahoo')
            
        Returns:
            pd.DataFrame: DataFrame with news data
        """
        # Set default dates if not provided
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        logger.info(f"Getting news for {symbol} from {start_date} to {end_date} using {source}")
        
        # Get news from the specified source
        if source == 'finnhub' and self.finnhub_client is not None:
            news_data = self._get_finnhub_company_news(symbol, start_date, end_date)
        elif source == 'newsapi' and self.newsapi_key:
            news_data = self._get_newsapi_company_news(symbol, start_date, end_date)
        elif source == 'yahoo':
            news_data = self._get_yahoo_company_news(symbol)
        else:
            logger.error(f"Unsupported news source: {source}")
            return None
        
        if news_data is None or news_data.empty:
            logger.warning(f"No news data returned for {symbol}")
            return None
        
        # Save to file
        filepath = os.path.join(self.data_dir, f"{symbol}_news_{start_date}_to_{end_date}_{source}.csv")
        news_data.to_csv(filepath, index=False)
        logger.info(f"Saved news data to {filepath}")
        
        return news_data
    
    def _get_finnhub_company_news(self, symbol, start_date, end_date):
        """Get company news from Finnhub."""
        try:
            news = self.finnhub_client.company_news(symbol, _from=start_date, to=end_date)
            
            if not news:
                logger.warning(f"No news returned from Finnhub for {symbol}")
                return None
            
            # Convert to DataFrame
            df = pd.DataFrame(news)
            
            # Process data
            if 'datetime' in df.columns:
                df['datetime'] = pd.to_datetime(df['datetime'], unit='s')
            
            # Add symbol column
            df['symbol'] = symbol
            
            # Add sentiment scores
            if 'summary' in df.columns:
                df['sentiment'] = df['summary'].apply(self._calculate_sentiment)
            
            return df
        
        except Exception as e:
            logger.error(f"Error getting news from Finnhub for {symbol}: {e}")
            return None
    
    def _get_newsapi_company_news(self, symbol, start_date, end_date):
        """Get company news from News API."""
        try:
            # Construct query
            query = f"{symbol} stock OR {self._get_company_name(symbol)}"
            
            # Make API request
            url = f"https://newsapi.org/v2/everything?q={query}&from={start_date}&to={end_date}&language=en&sortBy=publishedAt&apiKey={self.newsapi_key}"
            response = requests.get(url)
            
            if response.status_code != 200:
                logger.error(f"Error response from News API: {response.status_code}")
                return None
            
            data = response.json()
            
            if data['status'] != 'ok' or data['totalResults'] == 0:
                logger.warning(f"No news returned from News API for {symbol}")
                return None
            
            # Convert to DataFrame
            df = pd.DataFrame(data['articles'])
            
            # Process data
            if 'publishedAt' in df.columns:
                df['publishedAt'] = pd.to_datetime(df['publishedAt'])
            
            # Add symbol column
            df['symbol'] = symbol
            
            # Add sentiment scores
            if 'description' in df.columns:
                df['sentiment'] = df['description'].apply(self._calculate_sentiment)
            
            return df
        
        except Exception as e:
            logger.error(f"Error getting news from News API for {symbol}: {e}")
            return None
    
    def _get_yahoo_company_news(self, symbol):
        """Get company news from Yahoo Finance."""
        try:
            # Get ticker info
            ticker = yf.Ticker(symbol)
            
            # Get news
            news = ticker.news
            
            if not news:
                logger.warning(f"No news returned from Yahoo Finance for {symbol}")
                return None
            
            # Convert to DataFrame
            df = pd.DataFrame(news)
            
            # Process data
            if 'providerPublishTime' in df.columns:
                df['datetime'] = pd.to_datetime(df['providerPublishTime'], unit='s')
            
            # Add symbol column
            df['symbol'] = symbol
            
            # Add sentiment scores
            if 'title' in df.columns:
                df['sentiment'] = df['title'].apply(self._calculate_sentiment)
            
            return df
        
        except Exception as e:
            logger.error(f"Error getting news from Yahoo Finance for {symbol}: {e}")
            return None
    
    def get_market_news(self, category='general', min_id=None, source='finnhub'):
        """
        Get general market news.
        
        Args:
            category (str): News category ('general', 'forex', 'crypto', 'merger')
            min_id (int): Minimum news ID (for pagination)
            source (str): News source ('finnhub', 'newsapi')
            
        Returns:
            pd.DataFrame: DataFrame with news data
        """
        logger.info(f"Getting market news for category: {category}")
        
        # Get news from the specified source
        if source == 'finnhub' and self.finnhub_client is not None:
            try:
                news = self.finnhub_client.general_news(category, min_id)
                
                if not news:
                    logger.warning(f"No market news returned from Finnhub for category: {category}")
                    return None
                
                # Convert to DataFrame
                df = pd.DataFrame(news)
                
                # Process data
                if 'datetime' in df.columns:
                    df['datetime'] = pd.to_datetime(df['datetime'], unit='s')
                
                # Add category column
                df['category'] = category
                
                # Add sentiment scores
                if 'summary' in df.columns:
                    df['sentiment'] = df['summary'].apply(self._calculate_sentiment)
                
                # Save to file
                today = datetime.now().strftime('%Y-%m-%d')
                filepath = os.path.join(self.data_dir, f"market_news_{category}_{today}.csv")
                df.to_csv(filepath, index=False)
                logger.info(f"Saved market news to {filepath}")
                
                return df
            
            except Exception as e:
                logger.error(f"Error getting market news from Finnhub: {e}")
                return None
        
        elif source == 'newsapi' and self.newsapi_key:
            try:
                # Construct query based on category
                if category == 'general':
                    query = "stock market OR financial markets OR wall street"
                elif category == 'forex':
                    query = "forex OR currency market OR exchange rate"
                elif category == 'crypto':
                    query = "cryptocurrency OR bitcoin OR blockchain"
                elif category == 'merger':
                    query = "merger OR acquisition OR takeover"
                else:
                    query = "financial news"
                
                # Make API request
                url = f"https://newsapi.org/v2/everything?q={query}&language=en&sortBy=publishedAt&apiKey={self.newsapi_key}"
                response = requests.get(url)
                
                if response.status_code != 200:
                    logger.error(f"Error response from News API: {response.status_code}")
                    return None
                
                data = response.json()
                
                if data['status'] != 'ok' or data['totalResults'] == 0:
                    logger.warning(f"No market news returned from News API")
                    return None
                
                # Convert to DataFrame
                df = pd.DataFrame(data['articles'])
                
                # Process data
                if 'publishedAt' in df.columns:
                    df['publishedAt'] = pd.to_datetime(df['publishedAt'])
                
                # Add category column
                df['category'] = category
                
                # Add sentiment scores
                if 'description' in df.columns:
                    df['sentiment'] = df['description'].apply(self._calculate_sentiment)
                
                # Save to file
                today = datetime.now().strftime('%Y-%m-%d')
                filepath = os.path.join(self.data_dir, f"market_news_{category}_{today}.csv")
                df.to_csv(filepath, index=False)
                logger.info(f"Saved market news to {filepath}")
                
                return df
            
            except Exception as e:
                logger.error(f"Error getting market news from News API: {e}")
                return None
        
        else:
            logger.error(f"Unsupported news source: {source}")
            return None
    
    def _calculate_sentiment(self, text):
        """
        Calculate sentiment score for a text using VADER.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Dictionary with sentiment scores
        """
        if not text or not isinstance(text, str):
            return {'compound': 0, 'neg': 0, 'neu': 0, 'pos': 0}
        
        try:
            # VADER sentiment
            vader_scores = self.vader.polarity_scores(text)
            
            # TextBlob sentiment (as a backup/comparison)
            blob = TextBlob(text)
            textblob_polarity = blob.sentiment.polarity
            textblob_subjectivity = blob.sentiment.subjectivity
            
            # Combine scores
            scores = {
                'vader_compound': vader_scores['compound'],
                'vader_neg': vader_scores['neg'],
                'vader_neu': vader_scores['neu'],
                'vader_pos': vader_scores['pos'],
                'textblob_polarity': textblob_polarity,
                'textblob_subjectivity': textblob_subjectivity,
                # Combined score (weighted average)
                'combined_score': 0.7 * vader_scores['compound'] + 0.3 * textblob_polarity
            }
            
            return scores
        
        except Exception as e:
            logger.error(f"Error calculating sentiment: {e}")
            return {'compound': 0, 'neg': 0, 'neu': 0, 'pos': 0}
    
    def _get_company_name(self, symbol):
        """
        Get company name for a ticker symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            str: Company name
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            if 'longName' in info:
                return info['longName']
            elif 'shortName' in info:
                return info['shortName']
            else:
                return symbol
        except:
            return symbol
    
    def calculate_news_sentiment_for_period(self, symbol, start_date, end_date, source='finnhub'):
        """
        Calculate aggregate news sentiment for a period.
        
        Args:
            symbol (str): Ticker symbol
            start_date (str): Start date in 'YYYY-MM-DD' format
            end_date (str): End date in 'YYYY-MM-DD' format
            source (str): News source ('finnhub', 'newsapi', 'yahoo')
            
        Returns:
            dict: Dictionary with aggregate sentiment metrics
        """
        # Get news data
        news_data = self.get_company_news(symbol, start_date, end_date, source)
        
        if news_data is None or news_data.empty:
            logger.warning(f"No news data available for sentiment calculation")
            return {
                'symbol': symbol,
                'start_date': start_date,
                'end_date': end_date,
                'news_count': 0,
                'avg_sentiment': 0,
                'sentiment_trend': 'neutral'
            }
        
        # Extract sentiment scores
        if 'sentiment' in news_data.columns and isinstance(news_data['sentiment'].iloc[0], dict):
            # If sentiment is stored as a dictionary
            vader_scores = news_data['sentiment'].apply(lambda x: x.get('vader_compound', 0) if isinstance(x, dict) else 0)
            combined_scores = news_data['sentiment'].apply(lambda x: x.get('combined_score', 0) if isinstance(x, dict) else 0)
        else:
            # If no sentiment column or it's not a dictionary
            logger.warning("Sentiment data not available in expected format")
            return {
                'symbol': symbol,
                'start_date': start_date,
                'end_date': end_date,
                'news_count': len(news_data),
                'avg_sentiment': 0,
                'sentiment_trend': 'neutral'
            }
        
        # Calculate aggregate metrics
        avg_vader = vader_scores.mean()
        avg_combined = combined_scores.mean()
        
        # Determine sentiment trend
        if avg_combined > 0.2:
            trend = 'very positive'
        elif avg_combined > 0.05:
            trend = 'positive'
        elif avg_combined < -0.2:
            trend = 'very negative'
        elif avg_combined < -0.05:
            trend = 'negative'
        else:
            trend = 'neutral'
        
        # Return aggregate metrics
        return {
            'symbol': symbol,
            'start_date': start_date,
            'end_date': end_date,
            'news_count': len(news_data),
            'avg_vader_sentiment': avg_vader,
            'avg_combined_sentiment': avg_combined,
            'sentiment_trend': trend,
            'sentiment_breakdown': {
                'very_positive': (combined_scores > 0.2).sum(),
                'positive': ((combined_scores <= 0.2) & (combined_scores > 0.05)).sum(),
                'neutral': ((combined_scores <= 0.05) & (combined_scores >= -0.05)).sum(),
                'negative': ((combined_scores < -0.05) & (combined_scores >= -0.2)).sum(),
                'very_negative': (combined_scores < -0.2).sum()
            }
        }
      
    def process_real_time_news(self, symbol):
        """Continuously monitor and process news for a symbol"""
        while True:
            news = self.get_company_news(symbol, source='finnhub')
            if news is not None and not news.empty:
                news['sentiment'] = news['summary'].apply(self._calculate_sentiment)
                # Store in database
                self.sentiment_db.store_news(sentiment_data=news)
            time.sleep(300)  # Check every 5 minutes
    
    def get_recent_sentiment(self, symbol, window='1h'):
        """Get aggregated sentiment for recent period"""
        # Convert window to SQLite time modifier
        try:
            value = int(window[:-1])
            unit = window[-1].lower()
            
            if unit == 'h':
                modifier = f"-{value} hour"
            elif unit == 'm':
                modifier = f"-{value} minute"
            elif unit == 'd':
                modifier = f"-{value} day"
            else:
                modifier = "-1 hour"  # Default to 1 hour
                logger.warning(f"Invalid time unit '{unit}' in window '{window}'. Using default 1 hour")
        except ValueError:
            modifier = "-1 hour"
            logger.warning(f"Invalid window format '{window}'. Using default 1 hour")
        
        # Use parameterized query
        return self.sentiment_db.query(
            "SELECT AVG(combined_score) "
            "FROM news_sentiment "
            "WHERE symbol = ? "
            "AND timestamp >= datetime('now', ?)",
            (symbol, modifier)
            )

    def get_historical_sentiment(self, symbols, start_date, end_date):
        """
        Get historical sentiment scores for backtesting.
        
        Args:
            symbols (list): List of ticker symbols
            start_date (str): Start date in 'YYYY-MM-DD' format
            end_date (str): End date in 'YYYY-MM-DD' format
            
        Returns:
            dict: Dictionary mapping symbols to DataFrames with sentiment scores
        """
        sentiment_data = {}
        for symbol in symbols:
            try:
                # Generate random sentiment for backtesting (replace with real implementation)
                dates = pd.date_range(start=start_date, end=end_date)
                df = pd.DataFrame({
                    'date': dates,
                    'symbol': symbol,
                    'sentiment_score': np.random.uniform(-1, 1, len(dates))
                })
                df = df.set_index('date')
                sentiment_data[symbol] = df
                logger.info(f"Generated sentiment data for {symbol}")
            except Exception as e:
                logger.error(f"Error generating sentiment for {symbol}: {e}")
                sentiment_data[symbol] = pd.DataFrame()
                
        return sentiment_data
