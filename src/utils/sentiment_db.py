import sqlite3
import pandas as pd
from datetime import datetime
import os
import logging

logger = logging.getLogger(__name__)

class SentimentDatabase:
    def __init__(self, db_path='data/sentiment.db'):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)  # Ensure directory exists
        self.db_path = db_path
        self._create_tables()
    
    def _connect(self):
        """Create a new SQLite connection (thread-safe)."""
        return sqlite3.connect(self.db_path, check_same_thread=False)
    
    def _create_tables(self):
        """Ensure the news_sentiment table exists."""
        try:
            with self._connect() as conn:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS news_sentiment (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        symbol TEXT NOT NULL,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                        title TEXT,
                        summary TEXT,
                        vader_compound REAL,
                        textblob_polarity REAL,
                        combined_score REAL
                    )
                ''')
                conn.commit()  # Explicit commit for DDL
        except sqlite3.Error as e:
            logger.error(f"Error creating sentiment table: {e}", exc_info=True)
    
    def store_news(self, sentiment_data):
        """
        Store sentiment data into the database.
        Expects a DataFrame with columns: symbol, title, summary, sentiment[dict]
        """
        if sentiment_data.empty:
            logger.warning("No sentiment data to store.")
            return
        
        try:
            with self._connect() as conn:
                # Use executemany for batch insertion
                data_to_insert = []
                for _, row in sentiment_data.iterrows():
                    sentiment = row['sentiment']
                    data_to_insert.append((
                        row['symbol'],
                        row.get('title', ''),
                        row.get('summary', ''),
                        sentiment.get('vader_compound', 0),
                        sentiment.get('textblob_polarity', 0),
                        sentiment.get('combined_score', 0)
                    ))
                
                conn.executemany('''
                    INSERT INTO news_sentiment 
                    (symbol, title, summary, vader_compound, textblob_polarity, combined_score)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', data_to_insert)
                conn.commit()  # Explicit commit after batch
        except Exception as e:
            logger.error(f"Error storing sentiment data: {e}", exc_info=True)
    
    def query(self, sql, params=(), fetch_one=True):
        """
        Execute a query and return result.
        
        Args:
            sql (str): SQL query string.
            params (tuple): Parameters for the SQL query.
            fetch_one (bool): If True, return a single value; else return all rows.

        Returns:
            Single result or list of rows.
        """
        try:
            with self._connect() as conn:
                logger.debug(f"Executing SQL: {sql} with params {params}")
                cursor = conn.execute(sql, params)
                if fetch_one:
                    result = cursor.fetchone()
                    return result[0] if result else None
                return cursor.fetchall()
        except Exception as e:
            logger.error(f"Error executing query: {e}\nSQL: {sql}\nParams: {params}", exc_info=True)
            return None