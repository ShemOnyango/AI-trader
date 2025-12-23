#!/usr/bin/env python
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import time
import json
import os
import sys
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set up paths
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

# Import your trading system components
try:
    from src.utils.logger import setup_logger
    from src.data_collection.market_data import MarketDataCollector
    from src.models.model_factory import ModelFactory
    from src.strategy.strategy_factory import StrategyFactory
    from src.execution.backtest_engine import BacktestEngine
    from src.execution.live_trader import LiveTrader
    from src.analysis.technical import TechnicalAnalyzer
    from src.analysis.risk_metrics import RiskMetrics
    import config
    
    # Import specific models and strategies
    from src.models.ensemble_model import EnsembleModel
    from src.models.garch_model import GARCHModel
    from src.models.linear_model import LinearModel
    from src.models.random_forest_model import RandomForestModel
    from src.models.xgboost_model import XGBoostModel
    from src.strategy.ml_strategy import MLStrategy
    from src.strategy.ml_ensemble_strategy import MLEnsembleStrategy
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.stop()

# Configure logger
logger = setup_logger(config.LOGGING['level'], config.LOGGING['log_to_file'])

# Set page config
st.set_page_config(
    page_title="AI Trading System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main {
        background-color: #0E1117;
    }
    .stApp {
        background: linear-gradient(135deg, #0c0e15 0%, #1a1d2c 100%);
        color: #f0f2f6;
    }
    .sidebar .sidebar-content {
        background: #1a1d2c !important;
    }
    .st-bb {
        background-color: transparent;
    }
    .st-at {
        background-color: #2d3258;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #f0f2f6 !important;
    }
    .stButton>button {
        background: linear-gradient(45deg, #6a11cb 0%, #2575fc 100%);
        color: white;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
    }
    .stSelectbox, .stTextInput, .stNumberInput, .stDateInput {
        background-color: #1a1d2c;
        border-radius: 8px;
    }
    .metric-card {
        background: rgba(42, 49, 86, 0.7);
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 15px;
    }
    .progress-bar {
        height: 8px;
        background: #2d3258;
        border-radius: 4px;
        margin: 10px 0;
    }
    .progress-fill {
        height: 100%;
        background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%);
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'live_trading' not in st.session_state:
    st.session_state.live_trading = False
if 'backtest_results' not in st.session_state:
    st.session_state.backtest_results = None

# App title
st.title("📈 AI Trading System Dashboard")
st.caption("Advanced algorithmic trading platform with machine learning strategies")

# Sidebar navigation
with st.sidebar:
    st.header("Navigation")
    app_mode = st.radio("Select Module", 
                        ["Dashboard", "Data Collection", "Model Training", 
                         "Backtesting", "Live Trading", "Performance Analysis"])
    
    st.divider()
    st.header("Configuration")
    default_symbols = st.multiselect("Symbols", 
                                    config.TRADING['default_symbols'], 
                                    default=config.TRADING['default_symbols'])
    timeframe = st.selectbox("Timeframe", 
                            ["1m", "5m", "15m", "30m", "1h", "1d", "1wk"], 
                            index=4)
    
    st.divider()
    st.info("Powered by advanced ML models and real-time market data")

# Dashboard View
def dashboard_view():
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.subheader("System Overview")
        st.write("Monitor real-time market conditions and trading performance")
        
    # Market overview
    st.subheader("Market Overview")
    market_collector = MarketDataCollector()
    
    try:
        prices = market_collector.get_live_prices(default_symbols)
        price_data = []
        for symbol, price in prices.items():
            price_data.append({
                "Symbol": symbol,
                "Price": f"${price:.2f}",
                "Change": f"{np.random.uniform(-1.5, 2.5):.2f}%",
                "Status": "Up" if price > 100 else "Down"
            })
        
        st.dataframe(pd.DataFrame(price_data), hide_index=True)
        
        # Market chart
        fig = go.Figure()
        for symbol in default_symbols:
            df = market_collector.collect_historical_data([symbol], period='1d', interval='15m')[symbol]
            fig.add_trace(go.Scatter(
                x=df.index, 
                y=df['close'],
                mode='lines',
                name=symbol
            ))
        
        fig.update_layout(
            title="Real-time Price Movement",
            template="plotly_dark",
            xaxis_title="Time",
            yaxis_title="Price",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error loading market data: {e}")

# Data Collection View
def data_collection_view():
    st.subheader("📊 Market Data Collection")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        symbols = st.multiselect("Select Symbols", 
                                config.TRADING['default_symbols'], 
                                default=default_symbols)
        period = st.selectbox("Data Period", 
                             ["1d", "1wk", "1mo", "3mo", "6mo", "1y", "2y", "5y"], 
                             index=5)
    
    with col2:
        interval = st.selectbox("Time Interval", 
                              ["1m", "5m", "15m", "30m", "1h", "1d", "1wk"], 
                              index=4)
        source = st.selectbox("Data Source", 
                            ["yahoo", "alpha_vantage", "finnhub"], 
                            index=0)
    
    if st.button("Collect Data", key="collect_data"):
        with st.spinner("Collecting market data..."):
            try:
                collector = MarketDataCollector()
                data = collector.collect_historical_data(
                    symbols, 
                    period=period, 
                    interval=interval, 
                    source=source
                )
                
                st.success(f"Successfully collected data for {len(symbols)} symbols!")
                
                # Display sample data
                if symbols:
                    sample_symbol = symbols[0]
                    if sample_symbol in data and data[sample_symbol] is not None:
                        st.subheader(f"Sample Data: {sample_symbol}")
                        st.dataframe(data[sample_symbol].tail(10))
                        
                        # Plot data
                        fig = go.Figure()
                        df = data[sample_symbol]
                        fig.add_trace(go.Candlestick(
                            x=df.index,
                            open=df['open'],
                            high=df['high'],
                            low=df['low'],
                            close=df['close'],
                            name=sample_symbol
                        ))
                        
                        fig.update_layout(
                            title=f"{sample_symbol} Price Chart",
                            xaxis_title="Date",
                            yaxis_title="Price",
                            height=500,
                            template="plotly_dark"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error collecting data: {str(e)}")

# Model Training View
def model_training_view():
    st.subheader("🤖 Model Training")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        model_type = st.selectbox("Select Model", 
                                 ["linear", "random_forest", "xgboost", "ensemble", "garch"])
        symbols = st.multiselect("Training Symbols", 
                                config.TRADING['default_symbols'], 
                                default=default_symbols)
        
    with col2:
        period = st.selectbox("Training Period", 
                             ["3mo", "6mo", "1y", "2y", "5y", "10y"], 
                             index=2)
        features = st.multiselect("Features", 
                                 config.ML['default_features'], 
                                 default=config.ML['default_features'])
    
    if st.button("Train Model", key="train_model"):
        with st.spinner("Training model..."):
            try:
                model_factory = ModelFactory()
                model = model_factory.create_model(model_type)
                
                start_time = time.time()
                results = model.train(
                    symbols, 
                    features=features, 
                    period=period
                )
                training_time = time.time() - start_time
                
                st.success(f"Model trained in {training_time:.2f} seconds!")
                
                # Display results
                if symbols and results:
                    st.subheader("Training Results")
                    
                    # Create metrics cards
                    cols = st.columns(len(symbols))
                    for i, symbol in enumerate(symbols):
                        if symbol in results:
                            with cols[i]:
                                st.markdown(f"<div class='metric-card'>", unsafe_allow_html=True)
                                st.metric("Symbol", symbol)
                                if 'r2' in results[symbol].get('metrics', {}):
                                    st.metric("R² Score", f"{results[symbol]['metrics']['r2']:.4f}")
                                if 'rmse' in results[symbol].get('metrics', {}):
                                    st.metric("RMSE", f"{results[symbol]['metrics']['rmse']:.4f}")
                                st.markdown("</div>", unsafe_allow_html=True)
                
                # Feature importance visualization
                if model_type != "garch" and symbols:
                    st.subheader("Feature Importance")
                    symbol = st.selectbox("Select symbol to view feature importance", symbols)
                    
                    if symbol in results and 'feature_importance' in results[symbol]:
                        importance = results[symbol]['feature_importance']
                        importance_df = pd.DataFrame(
                            list(importance.items()), 
                            columns=['Feature', 'Importance']
                        ).sort_values('Importance', ascending=False)
                        
                        fig, ax = plt.subplots(figsize=(10, 6))
                        sns.barplot(
                            x='Importance', 
                            y='Feature', 
                            data=importance_df, 
                            palette="viridis",
                            ax=ax
                        )
                        ax.set_title(f"Feature Importance for {symbol}")
                        st.pyplot(fig)
                
            except Exception as e:
                st.error(f"Error training model: {str(e)}")

# Backtesting View
def backtesting_view():
    st.subheader("🔍 Strategy Backtesting")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        strategy_type = st.selectbox("Select Strategy", 
                                    ["ma_crossover", "rsi", "ml_strategy", "ml_ensemble"])
        symbols = st.multiselect("Backtest Symbols", 
                                config.TRADING['default_symbols'], 
                                default=default_symbols)
        
    with col2:
        start_date = st.date_input("Start Date", 
                                  value=datetime.now() - timedelta(days=365),
                                  max_value=datetime.now())
        end_date = st.date_input("End Date", 
                                value=datetime.now(),
                                max_value=datetime.now())
        capital = st.number_input("Initial Capital", 
                                 value=config.BACKTESTING['default_initial_capital'], 
                                 min_value=1000.0)
    
    if st.button("Run Backtest", key="run_backtest"):
        with st.spinner("Running backtest..."):
            try:
                strategy_factory = StrategyFactory()
                strategy = strategy_factory.create_strategy(strategy_type, config)
                backtest_engine = BacktestEngine(initial_capital=capital)
                
                results = backtest_engine.run(
                    strategy, 
                    symbols, 
                    start_date.strftime('%Y-%m-%d'), 
                    end_date.strftime('%Y-%m-%d')
                )
                
                st.session_state.backtest_results = results
                st.success("Backtest completed successfully!")
                
                # Display results
                if results:
                    display_backtest_results(results)
                
            except Exception as e:
                st.error(f"Error running backtest: {str(e)}")
    
    # Display cached results if available
    if st.session_state.backtest_results:
        st.subheader("Previous Backtest Results")
        display_backtest_results(st.session_state.backtest_results)

def display_backtest_results(results):
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Initial Capital", f"${results['initial_capital']:,.2f}")
    col2.metric("Final Capital", f"${results['final_capital']:,.2f}")
    col3.metric("Total Return", f"{results['total_return']*100:.2f}%")
    col4.metric("Annual Return", f"{results['annual_return']*100:.2f}%")
    
    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Sharpe Ratio", f"{results['sharpe_ratio']:.2f}")
    col6.metric("Max Drawdown", f"{results['max_drawdown']*100:.2f}%")
    col7.metric("Number of Trades", f"{len(results['trades'])}")
    
    # Equity curve
    st.subheader("Equity Curve")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=results['equity_curve'].index,
        y=results['equity_curve']['equity'],
        mode='lines',
        name='Equity',
        line=dict(color='#6a11cb', width=3)
    ))
    
    fig.update_layout(
        title="Portfolio Equity Curve",
        xaxis_title="Date",
        yaxis_title="Value",
        height=500,
        template="plotly_dark"
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Drawdown
    st.subheader("Drawdown")
    equity = results['equity_curve']['equity']
    rolling_max = equity.cummax()
    drawdown = (equity - rolling_max) / rolling_max * 100
    
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=drawdown.index,
        y=drawdown,
        fill='tozeroy',
        fillcolor='rgba(231, 76, 60, 0.5)',
        line=dict(color='rgba(231, 76, 60, 1)'),
        name='Drawdown'
    ))
    
    fig2.update_layout(
        title="Portfolio Drawdown",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        height=400,
        template="plotly_dark"
    )
    st.plotly_chart(fig2, use_container_width=True)
    
    # Trade analysis
    if results['trades']:
        st.subheader("Trade Analysis")
        trades_df = pd.DataFrame(results['trades'])
        st.dataframe(trades_df, hide_index=True)

# Live Trading View
def live_trading_view():
    st.subheader("🚀 Live Trading")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        strategy_type = st.selectbox("Trading Strategy", 
                                    ["ml_strategy", "ml_ensemble", "ma_crossover", "rsi"], 
                                    index=0)
        symbols = st.multiselect("Trading Symbols", 
                                config.TRADING['default_symbols'], 
                                default=default_symbols)
        
    with col2:
        risk_level = st.select_slider("Risk Level", 
                                     ["low", "medium", "high"], 
                                     value="medium")
        interval = st.selectbox("Trading Interval", 
                              ["1m", "5m", "15m", "30m", "1h"], 
                              index=2)
    
    # Live trading controls
    col_start, col_stop = st.columns([1, 1])
    with col_start:
        if st.button("Start Live Trading", type="primary", key="start_trading"):
            st.session_state.live_trading = True
            
    with col_stop:
        if st.button("Stop Live Trading", type="secondary", key="stop_trading"):
            st.session_state.live_trading = False
    
    # Status indicator
    status_placeholder = st.empty()
    if st.session_state.live_trading:
        status_placeholder.success("Live Trading Active")
        
        # Trading dashboard
        trading_dashboard_placeholder = st.empty()
        
        # Simulate live trading updates
        while st.session_state.live_trading:
            with trading_dashboard_placeholder.container():
                # Simulate market data
                collector = MarketDataCollector()
                prices = collector.get_live_prices(symbols)
                
                # Display current prices
                st.subheader("Current Prices")
                price_cols = st.columns(len(symbols))
                for i, symbol in enumerate(symbols):
                    with price_cols[i]:
                        st.metric(f"{symbol} Price", f"${prices.get(symbol, 0):.2f}")
                
                # Positions and P&L
                st.subheader("Positions")
                positions = [
                    {"Symbol": "AAPL", "Quantity": 100, "Avg Price": 150.25, "Current": 152.30, "P&L": "+$205.00"},
                    {"Symbol": "MSFT", "Quantity": 50, "Avg Price": 325.50, "Current": 327.80, "P&L": "+$115.00"}
                ]
                st.dataframe(pd.DataFrame(positions), hide_index=True)
                
                # Recent trades
                st.subheader("Recent Trades")
                trades = [
                    {"Time": datetime.now().strftime("%H:%M:%S"), "Symbol": "AAPL", "Action": "BUY", "Quantity": 100, "Price": 150.25},
                    {"Time": (datetime.now() - timedelta(minutes=5)).strftime("%H:%M:%S"), "Symbol": "MSFT", "Action": "BUY", "Quantity": 50, "Price": 325.50}
                ]
                st.dataframe(pd.DataFrame(trades), hide_index=True)
                
                # Account summary
                st.subheader("Account Summary")
                account_cols = st.columns(4)
                account_cols[0].metric("Equity", "$75,320.00")
                account_cols[1].metric("Cash", "$24,680.00")
                account_cols[2].metric("Today's P&L", "+$320.00")
                account_cols[3].metric("Total P&L", "+$2,150.00")
                
                # Sleep to simulate real-time updates
                time.sleep(5)
                trading_dashboard_placeholder.empty()
    else:
        status_placeholder.info("Live Trading Inactive")
        st.markdown("""
        <div style="background: rgba(42, 49, 86, 0.7); border-radius: 10px; padding: 20px; margin-top: 20px;">
            <h3>Ready to Start Trading?</h3>
            <p>Configure your strategy and click "Start Live Trading" to begin.</p>
            <p>Monitor positions, P&L, and account performance in real-time.</p>
        </div>
        """, unsafe_allow_html=True)

# Performance Analysis View
def performance_analysis_view():
    st.subheader("📊 Performance Analysis")
    
    # Strategy comparison
    st.markdown("### Strategy Comparison")
    
    # Sample strategy performance data
    strategies = ["ML Ensemble", "RSI Strategy", "MA Crossover", "LSTM Model"]
    metrics = {
        "Annual Return": [0.248, 0.162, 0.135, 0.201],
        "Max Drawdown": [-0.152, -0.218, -0.241, -0.187],
        "Sharpe Ratio": [1.82, 1.24, 1.05, 1.58],
        "Win Rate": [0.682, 0.574, 0.553, 0.624]
    }
    
    # Display metrics
    cols = st.columns(len(strategies))
    for i, strategy in enumerate(strategies):
        with cols[i]:
            st.markdown(f"<div class='metric-card'>", unsafe_allow_html=True)
            st.subheader(strategy)
            st.metric("Annual Return", f"{metrics['Annual Return'][i]*100:.1f}%")
            st.metric("Max Drawdown", f"{metrics['Max Drawdown'][i]*100:.1f}%")
            st.metric("Sharpe Ratio", f"{metrics['Sharpe Ratio'][i]:.2f}")
            st.metric("Win Rate", f"{metrics['Win Rate'][i]*100:.1f}%")
            st.markdown("</div>", unsafe_allow_html=True)
    
    # Performance charts
    st.markdown("### Performance Metrics")
    
    # Create tabs for different visualizations
    tab1, tab2, tab3 = st.tabs(["Equity Curve", "Drawdown", "Monthly Returns"])
    
    with tab1:
        # Sample equity curve data
        dates = pd.date_range(start="2023-01-01", periods=100)
        equity_curves = {
            "ML Ensemble": np.cumprod(1 + np.random.normal(0.0012, 0.015, 100)),
            "RSI Strategy": np.cumprod(1 + np.random.normal(0.0008, 0.018, 100)),
            "MA Crossover": np.cumprod(1 + np.random.normal(0.0007, 0.022, 100)),
            "LSTM Model": np.cumprod(1 + np.random.normal(0.0010, 0.017, 100))
        }
        
        fig = go.Figure()
        for strategy, equity in equity_curves.items():
            fig.add_trace(go.Scatter(
                x=dates,
                y=equity * 100000,
                mode='lines',
                name=strategy,
                line=dict(width=3)
            ))
        
        fig.update_layout(
            title="Strategy Equity Curves ($100,000 Initial)",
            xaxis_title="Date",
            yaxis_title="Equity",
            height=500,
            template="plotly_dark",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        # Sample drawdown data
        drawdowns = {
            "ML Ensemble": np.random.uniform(-0.15, -0.05, 100),
            "RSI Strategy": np.random.uniform(-0.22, -0.08, 100),
            "MA Crossover": np.random.uniform(-0.25, -0.10, 100),
            "LSTM Model": np.random.uniform(-0.19, -0.07, 100)
        }
        
        fig = go.Figure()
        for strategy, dd in drawdowns.items():
            fig.add_trace(go.Scatter(
                x=dates,
                y=dd * 100,
                mode='lines',
                name=strategy,
                line=dict(width=3)
            ))
        
        fig.update_layout(
            title="Strategy Drawdowns",
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            height=500,
            template="plotly_dark",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        # Sample monthly returns
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        monthly_returns = {
            "ML Ensemble": np.random.uniform(-0.05, 0.08, 12),
            "RSI Strategy": np.random.uniform(-0.08, 0.06, 12),
            "MA Crossover": np.random.uniform(-0.10, 0.05, 12),
            "LSTM Model": np.random.uniform(-0.07, 0.07, 12)
        }
        
        fig = go.Figure()
        for strategy, returns in monthly_returns.items():
            fig.add_trace(go.Bar(
                x=months,
                y=returns * 100,
                name=strategy
            ))
        
        fig.update_layout(
            title="Monthly Returns",
            xaxis_title="Month",
            yaxis_title="Return (%)",
            barmode='group',
            height=500,
            template="plotly_dark"
        )
        st.plotly_chart(fig, use_container_width=True)

# Main app routing
if app_mode == "Dashboard":
    dashboard_view()
elif app_mode == "Data Collection":
    data_collection_view()
elif app_mode == "Model Training":
    model_training_view()
elif app_mode == "Backtesting":
    backtesting_view()
elif app_mode == "Live Trading":
    live_trading_view()
elif app_mode == "Performance Analysis":
    performance_analysis_view()

# Footer
st.divider()
st.caption("© 2025 AI Trading System | Advanced Algorithmic Trading Platform")