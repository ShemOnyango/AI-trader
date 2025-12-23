from src.data_collection.market_data import MarketDataCollector

collector = MarketDataCollector(symbols=['AAPL'])
print(collector.get_live_price('AAPL'))
