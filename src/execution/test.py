def main():
    from src.execution.broker import PaperTradingBroker
    import random

    # 📦 Step 1: Create Broker
    broker = PaperTradingBroker(initial_balance=100000)
    broker.connect()

    # 📈 Step 2: Simulate Market Prices
    symbols = ['AAPL', 'TSLA', 'GOOGL']
    for symbol in symbols:
        price = round(random.uniform(100, 300), 2)
        broker.set_current_price(symbol, price)
        print(f"Set price for {symbol}: ${price}")

    # 💸 Step 3: Place Buy Orders
    for symbol in symbols:
        qty = 10
        order = broker.place_order(symbol=symbol, qty=qty, side='buy')
        print(f"\nPlaced BUY order: {order}")

    # 📊 Step 4: Account Summary
    print("\n📋 Account Info:")
    for k, v in broker.get_account_info().items():
        print(f"{k}: {v}")

    # 📌 Step 5: Position Overview
    print("\n📈 Current Positions:")
    for symbol, pos in broker.get_positions().items():
        print(f"{symbol}: {pos}")

    # ⚙️ Step 6: Test Auto Rules
    broker.set_position_rule("AAPL", stop_loss=80, take_profit=250)
    print("\nAuto Rules for AAPL:", broker.get_position_rules("AAPL"))

    # 📉 Step 7: Trigger Stop-Loss
    broker.set_current_price("AAPL", 75)
    print("\nPosition After Stop-Loss Trigger:", broker.get_position("AAPL"))

    # 🔁 Step 8: Reset and Re-test Take-Profit
    broker.reset()
    broker.set_current_price("AAPL", 150)
    broker.place_order("AAPL", 10, "buy")
    broker.set_position_rule("AAPL", take_profit=200)
    broker.set_current_price("AAPL", 205)
    print("\nPosition After Take-Profit Trigger:", broker.get_position("AAPL"))

    # ✅ Done
    print("\n🎉 Broker simulation complete.")

if __name__ == "__main__":
    main()
