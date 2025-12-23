"""
Broker module for executing trades.

This module provides a base class for broker integrations and implementations
for different brokers (Alpaca, Interactive Brokers, paper trading).
"""

import os
import json
import time
import logging
import uuid
from datetime import datetime
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd
import numpy as np

# Set up paths
root_dir = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.append(str(root_dir))

try:
    import config
    from src.utils.logger import get_logger
except ImportError as e:
    print(f"Error importing modules: {e}")
    # If config not found, use default values
    config = {
        'BROKER': {
            'name': 'paper_trading'
        }
    }
    from ..utils.logger import get_logger

logger = get_logger(__name__)


class Broker(ABC):
    """Base class for broker integrations."""
    
    def __init__(self, name="BaseBroker"):
        """
        Initialize the Broker.
        
        Args:
            name (str): Name of the broker
        """
        self.name = name
    
    @abstractmethod
    def connect(self):
        """
        Connect to the broker API.
        
        Returns:
            bool: True if connected successfully, False otherwise
        """
        pass
    
    @abstractmethod
    def get_account_info(self):
        """
        Get account information.
        
        Returns:
            dict: Account information
        """
        pass
    
    @abstractmethod
    def get_positions(self):
        """
        Get current positions.
        
        Returns:
            dict: Dictionary mapping symbols to positions
        """
        pass
    
    @abstractmethod
    def get_orders(self):
        """
        Get open orders.
        
        Returns:
            list: List of open orders
        """
        pass
    
    @abstractmethod
    def place_order(self, symbol, qty, side, order_type='market', time_in_force='day', limit_price=None, stop_price=None):
        """
        Place an order.
        
        Args:
            symbol (str): Ticker symbol
            qty (float): Quantity
            side (str): 'buy' or 'sell'
            order_type (str): 'market', 'limit', 'stop', 'stop_limit'
            time_in_force (str): 'day', 'gtc', 'ioc', 'fok'
            limit_price (float): Limit price (for limit and stop_limit orders)
            stop_price (float): Stop price (for stop and stop_limit orders)
            
        Returns:
            dict: Order information
        """
        pass
    
    @abstractmethod
    def cancel_order(self, order_id):
        """
        Cancel an order.
        
        Args:
            order_id (str): Order ID
            
        Returns:
            bool: True if canceled successfully, False otherwise
        """
        pass
    
    @abstractmethod
    def get_position(self, symbol):
        """
        Get position for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            dict: Position information
        """
        pass
    
    @abstractmethod
    def close_position(self, symbol):
        """
        Close position for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            dict: Order information
        """
        pass
    
    @abstractmethod
    def get_current_price(self, symbol):
        """
        Get current price for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            float: Current price
        """
        pass


class PaperTradingBroker(Broker):
    """Paper trading broker for backtesting and simulation."""
    
    def __init__(self, initial_balance=100000.0):
        """
        Initialize the PaperTradingBroker.
        
        Args:
            initial_balance (float): Initial account balance
        """
        super().__init__(name="PaperTrading")
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.positions = {}  # {symbol: {'qty': float, 'avg_price': float}}
        self.orders = {}  # {order_id: order_dict}
        self.order_history = []
        self.transaction_log = []
        self.data_dir = os.path.join(root_dir, 'data', 'paper_trading')
        os.makedirs(self.data_dir, exist_ok=True)
        self.prices = {}  # {symbol: price}
        self._load_state()
        self.position_rules = {}
        self.equity_history = []
    
    def set_position_rule(self, symbol, stop_loss=None, take_profit=None, close_percent=100):
        """
        Set stop-loss/take-profit rules for a position.

        Args:
            symbol (str): Ticker symbol
            stop_loss (float, optional): Stop-loss price
            take_profit (float, optional): Take-profit price
            close_percent (int, optional): Percent of position to close when triggered (default 100)

        Returns:
            bool: True if rules set successfully, False otherwise
        """
        if symbol not in self.positions:
            logger.error(f"No position for {symbol} to set rules")
            return False
        
        self.position_rules[symbol] = {
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'close_percent': min(100, max(0, close_percent))
        }
        logger.info(f"Set rules for {symbol}: SL={stop_loss}, TP={take_profit}")
        self._save_state()
        return True

    def get_position_rules(self, symbol):
        """
        Get stop-loss/take-profit rules for a symbol.

        Args:
            symbol (str): Ticker symbol

        Returns:
            dict: Rules for the symbol, or empty dict if none set
        """
        return self.position_rules.get(symbol, {})

    def _check_rules(self, symbol):
        """
        Internal: Check if the current price triggers any stop-loss, take-profit, or trailing stop rules.

        Args:
            symbol (str): Ticker symbol
        """
        if symbol not in self.position_rules:
            return
        
        rules = self.position_rules[symbol]
        price = self.get_current_price(symbol)
        if not price:
            return
        
        position = self.positions.get(symbol)
        if not position:
            return
        
        # Check stop-loss trigger
        if rules['stop_loss'] and price <= rules['stop_loss']:
            logger.info(f"Stop-loss triggered for {symbol} at {price}")
            self.close_position(symbol)
            del self.position_rules[symbol]
        
        if rules.get('trailing_stop'):
            # Update stop-loss if trailing stop is set and price has moved up
            current_price = self.prices[symbol]
            new_stop = current_price * (1 - rules['trailing_stop'])
            if new_stop > rules['stop_loss']:
                rules['stop_loss'] = new_stop
                logger.info(f"Trailing SL updated to {new_stop:.2f} for {symbol}")
        
        # Check take-profit trigger
        elif rules['take_profit'] and price >= rules['take_profit']:
            logger.info(f"Take-profit triggered for {symbol} at {price}")
            self.close_position(symbol)
            del self.position_rules[symbol]
    
    def connect(self):
        """
        Connect to the paper trading broker (no-op).
        
        Returns:
            bool: Always True for paper trading
        """
        logger.info("Connected to paper trading broker")
        return True
    
    def get_account_info(self):
        """
        Get account information.
        
        Returns:
            dict: Account information
        """
        # Calculate equity (balance + position values)
        positions_value = 0
        for symbol, position in self.positions.items():
            price = self.get_current_price(symbol)
            if price:
                positions_value += position['qty'] * price
        
        equity = self.balance + positions_value
        
        return {
            'balance': self.balance,
            'equity': equity,
            'buying_power': self.balance,
            'positions_value': positions_value
        }
    
    def get_positions(self):
        """
        Get current positions.
        
        Returns:
            dict: Dictionary mapping symbols to positions
        """
        positions = {}
        for symbol, position in self.positions.items():
            price = self.get_current_price(symbol)
            if price and position['qty'] > 0:
                market_value = position['qty'] * price
                unrealized_pl = market_value - (position['qty'] * position['avg_price'])
                unrealized_pl_pct = (unrealized_pl / (position['qty'] * position['avg_price'])) * 100
                
                positions[symbol] = {
                    'symbol': symbol,
                    'qty': position['qty'],
                    'avg_price': position['avg_price'],
                    'current_price': price,
                    'market_value': market_value,
                    'unrealized_pl': unrealized_pl,
                    'unrealized_pl_pct': unrealized_pl_pct
                }
        
        return positions
    
    def get_orders(self):
        """
        Get open orders.
        
        Returns:
            list: List of open orders
        """
        return list(self.orders.values())
    
    def place_order(self, symbol, qty, side, order_type='market', time_in_force='day', limit_price=None, stop_price=None):
        """
        Place an order.
        
        Args:
            symbol (str): Ticker symbol
            qty (float): Quantity
            side (str): 'buy' or 'sell'
            order_type (str): 'market', 'limit', 'stop', 'stop_limit'
            time_in_force (str): 'day', 'gtc', 'ioc', 'fok'
            limit_price (float): Limit price (for limit and stop_limit orders)
            stop_price (float): Stop price (for stop and stop_limit orders)
            
        Returns:
            dict: Order information
        """
        # Get current price
        price = self.get_current_price(symbol)
        if not price:
            logger.error(f"Cannot place order for {symbol}: no price information")
            return None
        
        # Create order ID
        order_id = str(uuid.uuid4())
        
        # Create order timestamp
        timestamp = datetime.now().isoformat()
        
        # Calculate order value
        order_value = qty * price
        
        # Check if we have enough buying power for buy orders
        if side == 'buy' and order_value > self.balance:
            logger.error(f"Cannot place buy order for {symbol}: insufficient funds")
            return None
        
        # Check if we have enough shares for sell orders
        if side == 'sell':
            position = self.positions.get(symbol, {'qty': 0})
            if qty > position['qty']:
                logger.error(f"Cannot place sell order for {symbol}: insufficient shares")
                return None
        
        # Create order object
        order = {
            'id': order_id,
            'symbol': symbol,
            'qty': qty,
            'side': side,
            'type': order_type,
            'time_in_force': time_in_force,
            'limit_price': limit_price,
            'stop_price': stop_price,
            'status': 'filled',  # Assume instant fill for paper trading
            'created_at': timestamp,
            'filled_at': timestamp,
            'filled_qty': qty,
            'filled_price': price,
            'filled_value': order_value
        }
        
        # Update balance and positions
        if side == 'buy':
            # Subtract order value from balance
            self.balance -= order_value
            
            # Update position
            if symbol in self.positions:
                # Update existing position
                current_qty = self.positions[symbol]['qty']
                current_avg_price = self.positions[symbol]['avg_price']
                new_qty = current_qty + qty
                if new_qty == 0:
                    new_avg_price = 0.0
                else:
                    new_avg_price = ((current_qty * current_avg_price) + (qty * price)) / new_qty

                self.positions[symbol] = {'qty': new_qty, 'avg_price': new_avg_price}
            else:
                # Create new position
                self.positions[symbol] = {'qty': qty, 'avg_price': price}
        
        elif side == 'sell':
            # Add order value to balance
            self.balance += order_value
            
            # Update position
            current_qty = self.positions[symbol]['qty']
            new_qty = current_qty - qty
            
            if new_qty > 0:
                # Keep position with same average price
                self.positions[symbol]['qty'] = new_qty
            else:
                # Remove position
                del self.positions[symbol]
        
        # Save order to history
        self.order_history.append(order)
        
        # Log transaction
        transaction = {
            'timestamp': timestamp,
            'type': 'order',
            'side': side,
            'symbol': symbol,
            'qty': qty,
            'price': price,
            'value': order_value,
            'balance_after': self.balance
        }
        self.transaction_log.append(transaction)
        
        # Save state
        self._save_state()
        
        logger.info(f"Placed {side} order for {qty} shares of {symbol} at {price}")
        
        account_info = self.get_account_info()
        self.equity_history.append(account_info['equity'])
        
        return order
    
    def update_equity(self):
        """
        Append current equity to the equity history.
        """
        account_info = self.get_account_info()
        self.equity_history.append(account_info['equity'])
    
    def get_price_history(self, symbol, lookback=90):
        """
        Get price history for a symbol.

        Args:
            symbol (str): Ticker symbol
            lookback (int): Number of periods to look back

        Returns:
            pd.Series: Simulated price history (placeholder)
        """
        return pd.Series(np.random.uniform(100, 200, size=lookback))
    
    def cancel_order(self, order_id):
        """
        Cancel an order.
        
        Args:
            order_id (str): Order ID
            
        Returns:
            bool: True if canceled successfully, False otherwise
        """
        if order_id in self.orders:
            order = self.orders[order_id]
            order['status'] = 'canceled'
            del self.orders[order_id]
            self.order_history.append(order)
            self._save_state()
            return True
        else:
            return False
    
    def get_position(self, symbol):
        """
        Get position for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            dict: Position information
        """
        if symbol in self.positions:
            price = self.get_current_price(symbol)
            if price:
                qty = self.positions[symbol]['qty']
                avg_price = self.positions[symbol]['avg_price']
                market_value = qty * price
                unrealized_pl = market_value - (qty * avg_price)
                unrealized_pl_pct = (unrealized_pl / (qty * avg_price)) * 100
                
                return {
                    'symbol': symbol,
                    'qty': qty,
                    'avg_price': avg_price,
                    'current_price': price,
                    'market_value': market_value,
                    'unrealized_pl': unrealized_pl,
                    'unrealized_pl_pct': unrealized_pl_pct
                }
        
        return None
    
    def close_position(self, symbol):
        """
        Close position for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            dict: Order information
        """
        if symbol in self.positions and self.positions[symbol]['qty'] > 0:
            qty = self.positions[symbol]['qty']
            return self.place_order(symbol, qty, 'sell')
        
        if symbol in self.position_rules:
            del self.position_rules[symbol]
            
        else:
            logger.warning(f"No position to close for {symbol}")
            return None
            
    def get_current_price(self, symbol):
        """
        Get current price for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            float: Current price
        """
        return self.prices.get(symbol)
    
    def set_current_price(self, symbol, price):
        """
        Set current price for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            price (float): Current price
        """
        self.prices[symbol] = price
        self._check_rules(symbol)
    
    def update_prices(self, prices):
        """
        Update current prices for multiple symbols.
        
        Args:
            prices (dict): Dictionary mapping symbols to prices
        """
        self.prices.update(prices)
        for symbol in prices:
            self._check_rules(symbol)
    
    def reset(self):
        """Reset the paper trading broker to initial state."""
        self.balance = self.initial_balance
        self.positions = {}
        self.orders = {}
        self.order_history = []
        self.transaction_log = []
        self.prices = {}
        self.position_rules = {}
        self._save_state()
        logger.info("Reset paper trading broker to initial state")
    
    def _save_state(self):
        """Save the current state to disk."""
        state = {
            'balance': self.balance,
            'positions': self.positions,
            'orders': self.orders,
            'order_history': self.order_history,
            'transaction_log': self.transaction_log,
            'position_rules': self.position_rules,
        }
        
        with open(os.path.join(self.data_dir, 'state.json'), 'w') as f:
            json.dump(state, f, indent=4)
    
    def bulk_update_prices(self, price_dict):
        """
        Update prices for many symbols efficiently and check rules for affected positions.

        Args:
            price_dict (dict): Mapping of symbols to prices
        """
        self.prices.update(price_dict)
        symbols_to_check = set(price_dict.keys()) & set(self.position_rules.keys())
        for symbol in symbols_to_check:
            self._check_rules(symbol)
      
    def _load_state(self):
        """Load the state from disk if it exists."""
        state_file = os.path.join(self.data_dir, 'state.json')
        if os.path.exists(state_file):
            try:
                with open(state_file, 'r') as f:
                    state = json.load(f)
                
                self.balance = state.get('balance', self.initial_balance)
                self.positions = state.get('positions', {})
                self.orders = state.get('orders', {})
                self.order_history = state.get('order_history', [])
                self.transaction_log = state.get('transaction_log', [])
                self.position_rules = state.get('position_rules', {})
                
                logger.info("Loaded paper trading state from disk")
            except Exception as e:
                logger.error(f"Error loading paper trading state: {e}")

    def get_account(self):
        """Alias for get_account_info for compatibility"""
        return self.get_account_info()

class AlpacaBroker(Broker):
    """Alpaca broker integration."""
    
    def __init__(self, api_key=None, api_secret=None, endpoint=None):
        """
        Initialize the AlpacaBroker.
        
        Args:
            api_key (str): Alpaca API key
            api_secret (str): Alpaca API secret
            endpoint (str): Alpaca API endpoint (paper or live)
        """
        super().__init__(name="Alpaca")
        
        # Get API credentials from config if not provided
        if api_key is None:
            api_key = config.BROKER.get('api_key')
        if api_secret is None:
            api_secret = config.BROKER.get('api_secret')
        if endpoint is None:
            endpoint = config.BROKER.get('endpoint')
        
        self.api_key = api_key
        self.api_secret = api_secret
        self.endpoint = endpoint
        self.api = None
    
    def connect(self):
        """
        Connect to the Alpaca API.
        
        Returns:
            bool: True if connected successfully, False otherwise
        """
        try:
            import alpaca_trade_api as tradeapi
            
            self.api = tradeapi.REST(
                key_id=self.api_key,
                secret_key=self.api_secret,
                base_url=self.endpoint
            )
            
            # Test connection
            account = self.api.get_account()
            logger.info(f"Connected to Alpaca: {account.status}")
            return True
        
        except Exception as e:
            logger.error(f"Error connecting to Alpaca: {e}")
            return False
    
    def get_account_info(self):
        """
        Get account information.
        
        Returns:
            dict: Account information
        """
        if self.api is None:
            logger.error("Not connected to Alpaca")
            return None
        
        try:
            account = self.api.get_account()
            return {
                'balance': float(account.cash),
                'equity': float(account.equity),
                'buying_power': float(account.buying_power),
                'positions_value': float(account.portfolio_value) - float(account.cash),
                'status': account.status,
                'daytrading_buying_power': float(account.daytrading_buying_power),
                'maintenance_margin': float(account.maintenance_margin)
            }
        
        except Exception as e:
            logger.error(f"Error getting account info from Alpaca: {e}")
            return None
    
    def get_positions(self):
        """
        Get current positions.
        
        Returns:
            dict: Dictionary mapping symbols to positions
        """
        if self.api is None:
            logger.error("Not connected to Alpaca")
            return {}
        
        try:
            positions = self.api.list_positions()
            
            result = {}
            for position in positions:
                symbol = position.symbol
                result[symbol] = {
                    'symbol': symbol,
                    'qty': float(position.qty),
                    'avg_price': float(position.avg_entry_price),
                    'current_price': float(position.current_price),
                    'market_value': float(position.market_value),
                    'unrealized_pl': float(position.unrealized_pl),
                    'unrealized_pl_pct': float(position.unrealized_plpc) * 100
                }
            
            return result
        
        except Exception as e:
            logger.error(f"Error getting positions from Alpaca: {e}")
            return {}
    
    def get_orders(self):
        """
        Get open orders.
        
        Returns:
            list: List of open orders
        """
        if self.api is None:
            logger.error("Not connected to Alpaca")
            return []
        
        try:
            orders = self.api.list_orders(status='open')
            
            result = []
            for order in orders:
                result.append({
                    'id': order.id,
                    'symbol': order.symbol,
                    'qty': float(order.qty),
                    'side': order.side,
                    'type': order.type,
                    'time_in_force': order.time_in_force,
                    'limit_price': float(order.limit_price) if order.limit_price else None,
                    'stop_price': float(order.stop_price) if order.stop_price else None,
                    'status': order.status,
                    'created_at': order.created_at.isoformat()
                })
            
            return result
        
        except Exception as e:
            logger.error(f"Error getting orders from Alpaca: {e}")
            return []
    
    def place_order(self, symbol, qty, side, order_type='market', time_in_force='day', limit_price=None, stop_price=None):
        """
        Place an order.
        
        Args:
            symbol (str): Ticker symbol
            qty (float): Quantity
            side (str): 'buy' or 'sell'
            order_type (str): 'market', 'limit', 'stop', 'stop_limit'
            time_in_force (str): 'day', 'gtc', 'ioc', 'fok'
            limit_price (float): Limit price (for limit and stop_limit orders)
            stop_price (float): Stop price (for stop and stop_limit orders)
            
        Returns:
            dict: Order information
        """
        if self.api is None:
            logger.error("Not connected to Alpaca")
            return None
        
        if not self.check_risk_constraints(symbol, qty, side):
            logger.warning(f"Risk constraints violated for {symbol} order")
            return None
        
        try:
            order = self.api.submit_order(
                symbol=symbol,
                qty=qty,
                side=side,
                type=order_type,
                time_in_force=time_in_force,
                limit_price=limit_price,
                stop_price=stop_price
            )
            
            return {
                'id': order.id,
                'symbol': order.symbol,
                'qty': float(order.qty),
                'side': order.side,
                'type': order.type,
                'time_in_force': order.time_in_force,
                'limit_price': float(order.limit_price) if order.limit_price else None,
                'stop_price': float(order.stop_price) if order.stop_price else None,
                'status': order.status,
                'created_at': order.created_at.isoformat()
            }
        
        except Exception as e:
            logger.error(f"Error placing order with Alpaca: {e}")
            return None
    
    def check_risk_constraints(self, symbol, qty, side) -> bool:
        """Check if order violates risk constraints"""
        # Get current positions and portfolio metrics
        positions = self.get_positions()
        portfolio_value = sum(p['market_value'] for p in positions.values())
        
        # Position size constraint
        position_size = qty * self.prices.get(symbol, 0)
        if position_size / portfolio_value > self.max_position_size:
            return False
            
        # Sector concentration constraint
        sector = self.get_sector(symbol)  # Implement sector lookup
        sector_exposure = sum(
            p['market_value'] for s, p in positions.items() 
            if self.get_sector(s) == sector
        )
        if (sector_exposure + position_size) / portfolio_value > self.max_sector_exposure:
            return False
            
        # Liquidity constraint
        if not self.check_liquidity(symbol, qty):
            return False
            
        return True
    
    def get_sector(self, symbol) -> str:
        """Get sector for a symbol (simplified)"""
        # Implement proper sector lookup (from API or local DB)
        return "Technology"  # Placeholder
    
    def check_liquidity(self, symbol, qty) -> bool:
        """Check if sufficient liquidity exists for the order"""
        # Implement using average daily volume or similar metric
        avg_volume = self.get_avg_volume(symbol)
        return qty < avg_volume * 0.1  # Don't exceed 10% of average daily volume
    
    def cancel_order(self, order_id):
        """
        Cancel an order.
        
        Args:
            order_id (str): Order ID
            
        Returns:
            bool: True if canceled successfully, False otherwise
        """
        if self.api is None:
            logger.error("Not connected to Alpaca")
            return False
        
        try:
            self.api.cancel_order(order_id)
            return True
        
        except Exception as e:
            logger.error(f"Error canceling order with Alpaca: {e}")
            return False
    
    def get_position(self, symbol):
        """
        Get position for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            dict: Position information
        """
        if self.api is None:
            logger.error("Not connected to Alpaca")
            return None
        
        try:
            position = self.api.get_position(symbol)
            
            return {
                'symbol': position.symbol,
                'qty': float(position.qty),
                'avg_price': float(position.avg_entry_price),
                'current_price': float(position.current_price),
                'market_value': float(position.market_value),
                'unrealized_pl': float(position.unrealized_pl),
                'unrealized_pl_pct': float(position.unrealized_plpc) * 100
            }
        
        except Exception as e:
            if '404' in str(e):
                # Position not found
                return None
            else:
                logger.error(f"Error getting position from Alpaca: {e}")
                return None
    
    def close_position(self, symbol):
        """
        Close position for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            dict: Order information
        """
        if self.api is None:
            logger.error("Not connected to Alpaca")
            return None
        
        try:
            order = self.api.close_position(symbol)
            
            return {
                'id': order.id,
                'symbol': order.symbol,
                'qty': float(order.qty),
                'side': order.side,
                'type': order.type,
                'time_in_force': order.time_in_force,
                'status': order.status,
                'created_at': order.created_at.isoformat()
            }
        
        except Exception as e:
            logger.error(f"Error closing position with Alpaca: {e}")
            return None
    
    def get_current_price(self, symbol):
        """
        Get current price for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            float: Current price
        """
        if self.api is None:
            logger.error("Not connected to Alpaca")
            return None
        
        try:
            # Get last trade
            trade = self.api.get_latest_trade(symbol)
            return float(trade.price)
        
        except Exception as e:
            logger.error(f"Error getting current price from Alpaca: {e}")
            return None

class InteractiveBrokersBroker(Broker):
    """Interactive Brokers integration."""
    
    def __init__(self, host='127.0.0.1', port=7497, client_id=1):
        """
        Initialize the InteractiveBrokersBroker.
        
        Args:
            host (str): TWS/IB Gateway host
            port (int): TWS/IB Gateway port
            client_id (int): Client ID
        """
        super().__init__(name="InteractiveBrokers")
        self.host = host
        self.port = port
        self.client_id = client_id
        self.ib = None
        self.connected = False
    
    def connect(self):
        """
        Connect to the Interactive Brokers API.
        
        Returns:
            bool: True if connected successfully, False otherwise
        """
        try:
            from ib_insync import IB
            
            self.ib = IB()
            self.ib.connect(self.host, self.port, clientId=self.client_id)
            self.connected = self.ib.isConnected()
            
            if self.connected:
                logger.info("Connected to Interactive Brokers")
                return True
            else:
                logger.error("Failed to connect to Interactive Brokers")
                return False
        
        except Exception as e:
            logger.error(f"Error connecting to Interactive Brokers: {e}")
            return False
    
    def get_account_info(self):
        """
        Get account information.
        
        Returns:
            dict: Account information
        """
        if not self.connected or self.ib is None:
            logger.error("Not connected to Interactive Brokers")
            return None
        
        try:
            # Get account summary
            account = self.ib.accountSummary()
            
            # Extract relevant fields
            result = {}
            for item in account:
                if item.tag == 'NetLiquidation':
                    result['equity'] = float(item.value)
                elif item.tag == 'AvailableFunds':
                    result['balance'] = float(item.value)
                elif item.tag == 'BuyingPower':
                    result['buying_power'] = float(item.value)
                elif item.tag == 'GrossPositionValue':
                    result['positions_value'] = float(item.value)
            
            return result
        
        except Exception as e:
            logger.error(f"Error getting account info from Interactive Brokers: {e}")
            return None
    
    def get_positions(self):
        """
        Get current positions.
        
        Returns:
            dict: Dictionary mapping symbols to positions
        """
        if not self.connected or self.ib is None:
            logger.error("Not connected to Interactive Brokers")
            return {}
        
        try:
            positions = self.ib.positions()
            
            result = {}
            for position in positions:
                symbol = position.contract.symbol
                avg_price = float(position.avgCost) / position.contract.multiplier
                qty = position.position
                
                # Get current price
                ticker = self.ib.reqMktData(position.contract)
                self.ib.sleep(1)  # Wait for data
                current_price = ticker.marketPrice()
                
                market_value = qty * current_price
                unrealized_pl = market_value - (qty * avg_price)
                unrealized_pl_pct = (unrealized_pl / (qty * avg_price)) * 100 if qty * avg_price != 0 else 0
                
                result[symbol] = {
                    'symbol': symbol,
                    'qty': qty,
                    'avg_price': avg_price,
                    'current_price': current_price,
                    'market_value': market_value,
                    'unrealized_pl': unrealized_pl,
                    'unrealized_pl_pct': unrealized_pl_pct
                }
            
            return result
        
        except Exception as e:
            logger.error(f"Error getting positions from Interactive Brokers: {e}")
            return {}
    
    def get_orders(self):
        """
        Get open orders.
        
        Returns:
            list: List of open orders
        """
        if not self.connected or self.ib is None:
            logger.error("Not connected to Interactive Brokers")
            return []
        
        try:
            orders = self.ib.openOrders()
            
            result = []
            for order in orders:
                result.append({
                    'id': order.orderId,
                    'symbol': order.contract.symbol,
                    'qty': order.totalQuantity,
                    'side': 'buy' if order.action == 'BUY' else 'sell',
                    'type': order.orderType.lower(),
                    'time_in_force': order.tif,
                    'limit_price': order.lmtPrice if order.orderType in ['LMT', 'STOP_LIMIT'] else None,
                    'stop_price': order.auxPrice if order.orderType in ['STP', 'STOP_LIMIT'] else None,
                    'status': order.status,
                    'created_at': order.time.isoformat() if hasattr(order, 'time') else None
                })
            
            return result
        
        except Exception as e:
            logger.error(f"Error getting orders from Interactive Brokers: {e}")
            return []
    
    def place_order(self, symbol, qty, side, order_type='market', time_in_force='day', limit_price=None, stop_price=None):
        """
        Place an order.
        
        Args:
            symbol (str): Ticker symbol
            qty (float): Quantity
            side (str): 'buy' or 'sell'
            order_type (str): 'market', 'limit', 'stop', 'stop_limit'
            time_in_force (str): 'day', 'gtc', 'ioc', 'fok'
            limit_price (float): Limit price (for limit and stop_limit orders)
            stop_price (float): Stop price (for stop and stop_limit orders)
            
        Returns:
            dict: Order information
        """
        if not self.connected or self.ib is None:
            logger.error("Not connected to Interactive Brokers")
            return None
        
        try:
            from ib_insync import Stock, Order
            
            # Create contract
            contract = Stock(symbol, 'SMART', 'USD')
            
            # Map order type
            ib_order_type_map = {
                'market': 'MKT',
                'limit': 'LMT',
                'stop': 'STP',
                'stop_limit': 'STOP_LIMIT'
            }
            ib_order_type = ib_order_type_map.get(order_type, 'MKT')
            
            # Map side
            ib_side = 'BUY' if side == 'buy' else 'SELL'
            
            # Map time in force
            ib_tif_map = {
                'day': 'DAY',
                'gtc': 'GTC',
                'ioc': 'IOC',
                'fok': 'FOK'
            }
            ib_tif = ib_tif_map.get(time_in_force, 'DAY')
            
            # Create order
            if ib_order_type == 'MKT':
                order = Order(
                    action=ib_side,
                    totalQuantity=qty,
                    orderType=ib_order_type,
                    tif=ib_tif
                )
            elif ib_order_type == 'LMT':
                order = Order(
                    action=ib_side,
                    totalQuantity=qty,
                    orderType=ib_order_type,
                    lmtPrice=limit_price,
                    tif=ib_tif
                )
            elif ib_order_type == 'STP':
                order = Order(
                    action=ib_side,
                    totalQuantity=qty,
                    orderType=ib_order_type,
                    auxPrice=stop_price,
                    tif=ib_tif
                )
            elif ib_order_type == 'STOP_LIMIT':
                order = Order(
                    action=ib_side,
                    totalQuantity=qty,
                    orderType=ib_order_type,
                    lmtPrice=limit_price,
                    auxPrice=stop_price,
                    tif=ib_tif
                )
            
            # Submit order
            trade = self.ib.placeOrder(contract, order)
            self.ib.sleep(1)  # Wait for order to be registered
            
            # Get order info
            return {
                'id': trade.order.orderId,
                'symbol': symbol,
                'qty': qty,
                'side': side,
                'type': order_type,
                'time_in_force': time_in_force,
                'limit_price': limit_price,
                'stop_price': stop_price,
                'status': trade.orderStatus.status,
                'created_at': datetime.now().isoformat()
            }
        
        except Exception as e:
            logger.error(f"Error placing order with Interactive Brokers: {e}")
            return None
    
    def cancel_order(self, order_id):
        """
        Cancel an order.
        
        Args:
            order_id (str): Order ID
            
        Returns:
            bool: True if canceled successfully, False otherwise
        """
        if not self.connected or self.ib is None:
            logger.error("Not connected to Interactive Brokers")
            return False
        
        try:
            # Find order
            orders = self.ib.openOrders()
            for order in orders:
                if order.orderId == int(order_id):
                    self.ib.cancelOrder(order)
                    return True
            
            logger.warning(f"Order {order_id} not found")
            return False
        
        except Exception as e:
            logger.error(f"Error canceling order with Interactive Brokers: {e}")
            return False
    
    def get_position(self, symbol):
        """
        Get position for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            dict: Position information
        """
        positions = self.get_positions()
        return positions.get(symbol)
    
    def close_position(self, symbol):
        """
        Close position for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            dict: Order information
        """
        position = self.get_position(symbol)
        if position is None:
            logger.warning(f"No position found for {symbol}")
            return None
        
        qty = abs(position['qty'])
        side = 'sell' if position['qty'] > 0 else 'buy'
        
        return self.place_order(symbol, qty, side)
    
    def get_current_price(self, symbol):
        """
        Get current price for a symbol.
        
        Args:
            symbol (str): Ticker symbol
            
        Returns:
            float: Current price
        """
        if not self.connected or self.ib is None:
            logger.error("Not connected to Interactive Brokers")
            return None
        
        try:
            from ib_insync import Stock
            
            # Create contract
            contract = Stock(symbol, 'SMART', 'USD')
            
            # Request market data
            ticker = self.ib.reqMktData(contract)
            self.ib.sleep(1)  # Wait for data
            
            # Get last price
            return ticker.marketPrice()
        
        except Exception as e:
            logger.error(f"Error getting current price from Interactive Brokers: {e}")
            return None

def create_broker(broker_type=None, **kwargs):
    """
    Create a broker instance.
    
    Args:
        broker_type (str): Type of broker to create
            ('paper_trading', 'alpaca', 'interactive_brokers')
        **kwargs: Additional keyword arguments for the broker
    
    Returns:
        Broker: Broker instance
    """
    if broker_type is None:
        # Get broker type from config
        broker_type = config.BROKER.get('name', 'paper_trading')
    
    if broker_type == 'paper_trading':
        return PaperTradingBroker(**kwargs)
    elif broker_type == 'alpaca':
        return AlpacaBroker(**kwargs)
    elif broker_type == 'interactive_brokers':
        return InteractiveBrokersBroker(**kwargs)
    else:
        logger.error(f"Unsupported broker type: {broker_type}")
        return None

def test_auto_trading():
    """Test automated trading features"""
    broker = PaperTradingBroker(initial_balance=100000)
    broker.connect()
    
    # Setup initial position
    broker.set_current_price("AAPL", 150)
    broker.place_order("AAPL", 10, "buy")
    
    # Configure auto-rules
    broker.set_position_rule("AAPL", stop_loss=140, take_profit=160)
    print("Position rules:", broker.get_position_rules("AAPL"))
    
    # Test stop-loss trigger
    print("\n--- Testing stop-loss ---")
    broker.set_current_price("AAPL", 139)
    print("Position after SL:", broker.get_position("AAPL"))  # Should be None
    
    # Reset and test take-profit
    broker.reset()
    broker.set_current_price("AAPL", 150)
    broker.place_order("AAPL", 10, "buy")
    broker.set_position_rule("AAPL", take_profit=160)
    
    print("\n--- Testing take-profit ---")
    broker.set_current_price("AAPL", 161)
    print("Position after TP:", broker.get_position("AAPL"))  # Should be None

def main():
    broker = PaperTradingBroker(initial_balance=10000)  # Lower balance for edge case testing
    broker.connect()

    print("\n📈 Initial account info:")
    print(broker.get_account_info())

    # Set prices for multiple symbols
    broker.set_current_price("AAPL", 150.0)
    broker.set_current_price("MSFT", 300.0)
    broker.set_current_price("GOOG", 2800.0)  # High-priced stock

    # ========================
    # 1. Basic Buy/Sell Test
    # ========================
    print("\n" + "="*50)
    print("💵 TEST 1: BASIC BUY/SELL OPERATIONS")
    print("="*50)
    
    # Place a buy order
    print("\n🛒 Placing BUY order for AAPL...")
    order = broker.place_order("AAPL", qty=10, side="buy")
    print("Order:", order)

    # Check position
    print("\n📦 Current positions:")
    print(broker.get_positions())

    # Check updated account info
    print("\n💰 Updated account info after buy:")
    print(broker.get_account_info())

    # Place a sell order
    print("\n💼 Placing SELL order for AAPL...")
    order = broker.place_order("AAPL", qty=10, side="sell")
    print("Order:", order)

    # =============================
    # 2. Insufficient Funds Test
    # =============================
    print("\n" + "="*50)
    print("🚫 TEST 2: INSUFFICIENT FUNDS")
    print("="*50)
    
    print("\n💸 Attempting large AAPL buy (1000 shares @ $150 = $150,000)")
    order = broker.place_order("AAPL", qty=1000, side="buy")
    print("Result:", "Failed" if order is None else "Unexpected Success!")

    # ================================
    # 3. Insufficient Positions Test
    # ================================
    print("\n" + "="*50)
    print("📉 TEST 3: INSUFFICIENT POSITIONS")
    print("="*50)
    
    print("\n📉 Attempting to sell AAPL without position")
    order = broker.place_order("AAPL", qty=5, side="sell")
    print("Result:", "Failed" if order is None else "Unexpected Success!")

    # =========================
    # 4. Fractional Shares Test
    # =========================
    print("\n" + "="*50)
    print("🧩 TEST 4: FRACTIONAL SHARES")
    print("="*50)
    
    print("\n🧩 Buying fractional share of GOOG (0.5 shares)")
    order = broker.place_order("GOOG", qty=0.5, side="buy")
    if order:
        print("Order:", order)
        print("\n📦 Position after fractional buy:")
        print(broker.get_position("GOOG"))
        
        # Sell fractional
        print("\n💼 Selling fractional share")
        sell_order = broker.place_order("GOOG", qty=0.5, side="sell")
        print("Sell Order:", sell_order)
    else:
        print("Fractional shares not supported")

    # ========================
    # 5. Stop-Loss Rules Test
    # ========================
    print("\n" + "="*50)
    print("🛑 TEST 5: STOP-LOSS RULES")
    print("="*50)
    
    # Create position
    print("\n🛒 Buying MSFT @ $300")
    broker.place_order("MSFT", qty=5, side="buy")
    
    # Set stop-loss
    print("\n⚠️ Setting stop-loss at $280 (6.7% drop)")
    broker.set_position_rule("MSFT", stop_loss=280)
    
    # Trigger stop-loss
    print("\n📉 Updating price to $275 (below stop-loss)")
    broker.set_current_price("MSFT", 275)
    
    # Check if position closed
    print("\n📦 Positions after stop-loss trigger:")
    print(broker.get_positions())

    # ===========================
    # 6. Take-Profit Rules Test
    # ===========================
    print("\n" + "="*50)
    print("🎯 TEST 6: TAKE-PROFIT RULES")
    print("="*50)
    
    # Create new position
    print("\n🛒 Buying AAPL @ $150")
    broker.place_order("AAPL", qty=10, side="buy")
    
    # Set take-profit
    print("\n🎯 Setting take-profit at $165 (10% gain)")
    broker.set_position_rule("AAPL", take_profit=165)
    
    # Trigger take-profit
    print("\n📈 Updating price to $170 (above take-profit)")
    broker.set_current_price("AAPL", 170)
    
    # Check if position closed
    print("\n📦 Positions after take-profit trigger:")
    print(broker.get_positions())

    # ========================
    # 7. Trailing Stop Test
    # ========================
    print("\n" + "="*50)
    print("🏃 TEST 7: TRAILING STOP")
    print("="*50)
    
    # Create position
    print("\n🛒 Buying MSFT @ $300")
    broker.place_order("MSFT", qty=5, side="buy")
    
    # Set trailing stop (5%)
    print("\n🏃 Setting 5% trailing stop")
    broker.set_position_rule("MSFT", trailing_stop=0.05)
    
    # Price increases
    print("\n📈 Price increasing to $315")
    broker.set_current_price("MSFT", 315)  # Should update stop to 315*0.95=299.25
    
    # Price drops
    print("\n📉 Price dropping to $298 (below trailing stop)")
    broker.set_current_price("MSFT", 298)
    
    # Check if position closed
    print("\n📦 Positions after trailing stop trigger:")
    print(broker.get_positions())

    # ========================
    # 8. Bulk Price Update Test
    # ========================
    print("\n" + "="*50)
    print("📊 TEST 8: BULK PRICE UPDATE")
    print("="*50)
    
    # Create positions
    broker.place_order("AAPL", qty=5, side="buy")
    broker.place_order("MSFT", qty=3, side="buy")
    
    # Set rules
    broker.set_position_rule("AAPL", stop_loss=140)
    broker.set_position_rule("MSFT", take_profit=350)
    
    # Bulk update
    print("\n🔄 Bulk updating prices (AAPL:$135, MSFT:$360)")
    broker.update_prices({
        "AAPL": 135,  # Triggers stop-loss
        "MSFT": 360    # Triggers take-profit
    })
    
    # Check positions
    print("\n📦 Positions after bulk update:")
    print(broker.get_positions())

    # ========================
    # 9. State Persistence Test
    # ========================
    print("\n" + "="*50)
    print("💾 TEST 9: STATE PERSISTENCE")
    print("="*50)
    
    # Create state
    print("\n🛒 Buying AAPL @ $150")
    broker.place_order("AAPL", qty=10, side="buy")
    
    # Save state
    print("\n💾 Saving broker state...")
    broker._save_state()
    
    # Create new broker instance
    print("\n🔄 Creating new broker instance")
    new_broker = PaperTradingBroker()
    new_broker.connect()
    
    # Load state
    print("\n🔃 Loading state into new broker...")
    new_broker._load_state()
    
    # Check state
    print("\n📦 Positions in new broker instance:")
    print(new_broker.get_positions())
    print("\n💰 Account info in new broker instance:")
    print(new_broker.get_account_info())

    # Final account
    print("\n✅ FINAL ACCOUNT INFO:")
    print(broker.get_account_info())

if __name__ == "__main__":
    main()