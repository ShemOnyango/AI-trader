from src.execution.backtest_engine import BacktestEngine
from src.strategy.ml_ensemble_strategy import MLEnsembleStrategy

def main():
    # ✅ Initialize your strategy with test parameters
    strategy = MLEnsembleStrategy(
        name="ML_Ensemble_Debug",
        model_types=["random_forest", "gradient_boosting"],  # adjust based on available models
        input_window=30,
        threshold=0.01,
        stop_loss=0.02,
        take_profit=0.04
    )

    # ✅ Initialize BacktestEngine
    engine = BacktestEngine(
        initial_capital=100000,
        commission_rate=0.001,
        slippage=0.001
    )

    # ✅ Run backtest
    results = engine.run(
        strategy=strategy,
        symbols=["AAPL", "MSFT", "GOOG"],
        start_date="2010-01-01",
        end_date="2025-07-10",
        interval="1d",
        source="yahoo"
    )

    # ✅ Display results
    engine.analyze_results(results)

if __name__ == "__main__":
    main()
