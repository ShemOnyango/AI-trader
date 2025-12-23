import pandas as pd
import os

from src.analysis.technical import add_technical_indicators
from src.models.linear_model import LinearModel
from src.models.xgboost_model import XGBoostModel
from src.models.ensemble_model import EnsembleModel
from src.models.garch_model import GARCHModel
from src.models.prophet_model import ProphetModel
from src.models.random_forest_model import RandomForestModel
from src.models.lstm_model import LSTMModel

def load_data(filepath: str):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found at {filepath}")
    df = pd.read_csv(filepath, index_col="timestamp", parse_dates=True)
    df = add_technical_indicators(df)
    return df


def train_linear(df):
    print(">> Training LinearRegressionModel")
    model = LinearModel()
    symbols = ['AAPL']
    model.train(symbols = symbols)
    print("✔ Saved linear model.\n")

def train_random_forest(df):
    print(">> Training RandomForestModel")
    model = RandomForestModel()
    symbols = ["AAPL"]  # or any symbols you're training on
    model.train(symbols=symbols)
    print("✔ Saved Random Forest model.\n")


def train_xgboost(df):
    print(">> Training XGBoostModel")
    model = XGBoostModel()
    symbols = ['AAPL']
    model.train(symbols=symbols)
    print("✔ Saved XGBoost model.\n")

def train_ensemble(df):
    print(">> Training EnsembleModel (Linear + XGBoost)")
    model = EnsembleModel()
    symbols = ['AAPL']
    model.train(symbols=symbols)
    print("✔ Saved ensemble model.\n")

def train_garch(symbols):
    print(">> Training GARCHModel (Volatility)")
    model = GARCHModel()
    results = model.train(symbols)
    print("✔ Saved GARCH model for symbols:", symbols)
    for symbol, res in results.items():
        if 'metrics' in res:
            print(f"{symbol}: Forecasted Volatility Metrics: {res['metrics']}")

def train_prophet(df):
    print(">> Training ProphetModel (Trend Forecasting)")
    model = ProphetModel()
    model.train(df)
    forecast = model.predict_latest()
    model.save()
    print("✔ Saved Prophet model.")
    print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(1), "\n")


def train_lstm(df):
    print(">> Training LSTMModel")

    df = df.dropna().copy()
    model = LSTMModel()
    model.train(symbols=["AAPL"])

    print("✔ Saved LSTM model.\n")


if __name__ == "__main__":
    try:
        filepath = "data/AAPL_1d_yahoo.csv"  # Adjust as needed
        df = load_data(filepath)

        train_linear(df)
        train_xgboost(df)
        train_random_forest(df)
        train_ensemble(df)
        train_lstm(df)
        train_garch(df)
        train_prophet(df)

        print("🎉 All models trained and saved successfully!")

    except Exception as e:
        print(f"❌ Error during training: {e}")

