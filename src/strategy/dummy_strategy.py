# src/strategy/dummy_strategy.py

class DummyStrategy:
    def __init__(self, name="DummyStrategy"):
        self.name = name
        self.positions = {}

    def update_positions(self, positions):
        self.positions = positions

    def generate_signals(self, data, sentiment_data=None):
        # Just return a dummy "buy" signal for test
        signals = {}
        for symbol, df in data.items():
            if df is not None and not df.empty:
                signals[symbol] = df.copy()
                signals[symbol]['signal'] = 'buy'
        return signals

    def execute_signals(self, signals, prices, broker):
        executed_orders = []
        for symbol, df in signals.items():
            if df.empty or symbol not in prices:
                continue
            price = prices[symbol]
            qty = 1  # Always buy 1 unit
            order = broker.place_order(symbol, qty, 'buy')
            if order:
                executed_orders.append(order)
        return executed_orders
