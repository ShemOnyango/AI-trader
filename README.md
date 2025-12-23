# Advanced AI Trading Algorithm

An intelligent trading system that combines machine learning, deep learning, technical analysis, and sentiment analysis to predict stock movements and execute trades automatically.

## Features

- **Data Collection**: Fetch historical and real-time market data from multiple sources
- **Technical Analysis**: Calculate traditional and advanced technical indicators
- **Machine Learning**: Predict price movements using various ML algorithms
- **Deep Learning**: Use neural networks for pattern recognition in price data
- **Sentiment Analysis**: Extract insights from financial news and social media
- **Backtesting**: Test strategies against historical data
- **Live Trading**: Execute trades based on signals with risk management
- **Performance Monitoring**: Track and visualize trading performance

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/AI_trading.git
cd AI_trading

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

1. Copy `config_example.py` to `config.py`
2. Add your API keys for data providers and brokers
3. Configure your risk parameters and trading preferences

## Usage

### Backtesting a Strategy

```bash
python -m src.main backtest --strategy ml_ensemble --start-date 2021-01-01 --end-date 2021-12-31 --symbols AAPL MSFT GOOG
```
 
### Running Live Trading

```bash
python -m src.main trade --strategy ml_ensemble --symbols AAPL MSFT GOOG --risk-level medium
```

### Training Models

```bash
python -m src.main train --model lstm --symbols AAPL --period 2y
```

## Project Structure

```
AI_trading/
├── data/                      # Data storage
├── docs/                      # Documentation
├── logs/                      # Log files
├── notebooks/                 # Jupyter notebooks for analysis
├── src/                       # Source code
│   ├── data_collection/       # Data collection modules
│   ├── models/                # ML/DL models
│   ├── analysis/              # Technical and sentiment analysis
│   ├── strategy/              # Trading strategies
│   ├── execution/             # Trade execution
│   └── utils/                 # Utility functions
└── tests/                     # Unit tests
```

## Mathematical Models

See [docs/mathematical_models.md](docs/mathematical_models.md) for detailed explanations of the mathematical foundations behind the trading algorithms.

## License

MIT