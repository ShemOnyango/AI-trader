import pandas as pd
from src.analysis.technical import add_technical_indicators
df = pd.read_csv("data/AAPL_1d_yahoo.csv", index_col="timestamp", parse_dates=True)
df = add_technical_indicators(df)
print(df.columns)
