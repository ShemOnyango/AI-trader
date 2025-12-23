"""
Logging utilities for the AI Trading System.
"""

import logging
import os
from datetime import datetime
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

try:
    import config
except ImportError:
    # If config not found, use default values
    config = {
        'LOGGING': {
            'log_dir': 'logs/',
            'level': 'INFO'
        }
    }

def setup_logger(level='INFO', log_to_file=True):
    """
    Set up the logger for the trading system.
    
    Args:
        level (str): Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
        log_to_file (bool): Whether to log to a file
        
    Returns:
        logging.Logger: Configured logger instance
    """
    # Convert string level to logging level
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f'Invalid log level: {level}')
    
    # Create root logger
    logger = logging.getLogger()
    logger.setLevel(numeric_level)
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    
    # Add console handler to logger
    logger.addHandler(console_handler)
    
    # Add file handler if requested
    if log_to_file:
        # Create logs directory if it doesn't exist
        log_dir = config.LOGGING['log_dir']
        os.makedirs(log_dir, exist_ok=True)
        
        # Create file handler
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f'trading_{timestamp}.log')
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        
        # Add file handler to logger
        logger.addHandler(file_handler)
        logger.info(f"Logging to file: {log_file}")
    
    return logger


def get_logger(name):
    """
    Get a logger with the given name.
    
    Args:
        name (str): Logger name (typically __name__ of the calling module)
        
    Returns:
        logging.Logger: Logger instance
    """
    return logging.getLogger(name)