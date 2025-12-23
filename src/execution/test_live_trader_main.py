# src/execution/test_live_trader_main.py

import time
from src.execution.live_trader import LiveTrader
from src.strategy.dummy_strategy import DummyStrategy  # or use a simple custom ML strategy

if __name__ == "__main__":
    # Define symbols to test with
    symbols = ['AAPL', 'MSFT']

    # Instantiate a dummy or actual strategy
    strategy = DummyStrategy(name="DummyLiveTest")

    # Initialize LiveTrader with the strategy and paper broker
    trader = LiveTrader(strategy=strategy, broker_type='paper_trading', risk_level='medium')

    try:
        # Start live trading in another thread (non-blocking)
        print("Starting live trader...")
        trader.run(symbols=symbols, interval='1d')

        # Let it run for a short while (e.g., 30 seconds)
        time.sleep(30)

    except KeyboardInterrupt:
        print("Interrupted manually.")

    finally:
        # Ensure we stop the trading loop cleanly
        print("Stopping live trader...")
        trader.stop()
        print("Live trading test completed.")
