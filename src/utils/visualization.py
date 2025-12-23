"""
Visualization utilities for the AI Trading System.
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
import os

def setup_plot_style():
    """Set up matplotlib style for consistent visualizations."""
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.rcParams['figure.figsize'] = (14, 8)
    plt.rcParams['font.size'] = 12
    sns.set_palette('viridis')


def save_figure(fig, filename, directory='figures'):
    """
    Save a matplotlib figure to a file.
    
    Args:
        fig (matplotlib.figure.Figure): Figure to save
        filename (str): Filename without extension
        directory (str): Directory to save the figure
    """
    # Create directory if it doesn't exist
    os.makedirs(directory, exist_ok=True)
    
    # Save figure
    filepath = os.path.join(directory, f"{filename}.png")
    fig.savefig(filepath, bbox_inches='tight', dpi=300)
    print(f"Figure saved to {filepath}")


def plot_price_data(df, ticker, ax=None, volume=True):
    """
    Plot price data for a ticker.
    
    Args:
        df (pd.DataFrame): DataFrame containing price data
        ticker (str): Ticker symbol
        ax (matplotlib.axes.Axes, optional): Axes to plot on
        volume (bool): Whether to include volume subplot
    
    Returns:
        matplotlib.figure.Figure: Figure containing the plot
    """
    setup_plot_style()
    
    if ax is None:
        if volume:
            fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
        else:
            fig, ax1 = plt.subplots()
    else:
        ax1 = ax
        fig = ax1.figure
    
    # Plot price data
    ax1.plot(df.index, df['Close'], label='Close Price', linewidth=2)
    
    # Format x-axis
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    
    # Add title and labels
    ax1.set_title(f'{ticker} Price History', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Price ($)', fontsize=14)
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # Add volume subplot if requested
    if volume and 'Volume' in df.columns:
        ax2.bar(df.index, df['Volume'], color='navy', alpha=0.5)
        ax2.set_ylabel('Volume', fontsize=14)
        ax2.grid(True, linestyle='--', alpha=0.7)
    
    fig.tight_layout()
    return fig


def plot_strategy_returns(returns, benchmark_returns=None, drawdown=True):
    """
    Plot strategy returns and drawdowns.
    
    Args:
        returns (pd.Series): Strategy returns series
        benchmark_returns (pd.Series, optional): Benchmark returns for comparison
        drawdown (bool): Whether to include drawdown subplot
    
    Returns:
        matplotlib.figure.Figure: Figure containing the plot
    """
    setup_plot_style()
    
    if drawdown:
        fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    else:
        fig, ax1 = plt.subplots()
    
    # Calculate cumulative returns
    cum_returns = (1 + returns).cumprod() - 1
    
    # Plot strategy returns
    ax1.plot(cum_returns.index, cum_returns * 100, label='Strategy', linewidth=2, color='green')
    
    # Plot benchmark if provided
    if benchmark_returns is not None:
        cum_benchmark = (1 + benchmark_returns).cumprod() - 1
        ax1.plot(cum_benchmark.index, cum_benchmark * 100, label='Benchmark', linewidth=2, color='gray', alpha=0.7)
    
    # Format x-axis
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    
    # Add title and labels
    ax1.set_title('Strategy Performance', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Cumulative Returns (%)', fontsize=14)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend(loc='upper left')
    
    # Add drawdown subplot if requested
    if drawdown:
        # Calculate drawdowns
        rolling_max = cum_returns.cummax()
        drawdowns = (cum_returns - rolling_max) / (1 + rolling_max) * 100
        
        ax2.fill_between(drawdowns.index, drawdowns, 0, color='red', alpha=0.3)
        ax2.set_ylabel('Drawdown (%)', fontsize=14)
        ax2.grid(True, linestyle='--', alpha=0.7)
    
    fig.tight_layout()
    return fig


def plot_feature_importance(model, feature_names, top_n=20):
    """
    Plot feature importances for a model.
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names (list): List of feature names
        top_n (int): Number of top features to show
    
    Returns:
        matplotlib.figure.Figure: Figure containing the plot
    """
    setup_plot_style()
    
    # Get feature importances
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        raise AttributeError("Model does not have feature_importances_ attribute")
    
    # Create DataFrame for plotting
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    # Sort by importance and take top N
    importance_df = importance_df.sort_values('Importance', ascending=False).head(top_n)
    
    # Create plot
    fig, ax = plt.subplots()
    sns.barplot(x='Importance', y='Feature', data=importance_df, ax=ax)
    
    # Add title and labels
    ax.set_title('Feature Importance', fontsize=16, fontweight='bold')
    ax.set_xlabel('Importance', fontsize=14)
    ax.set_ylabel('Feature', fontsize=14)
    
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm, class_names):
    """
    Plot confusion matrix.
    
    Args:
        cm (numpy.ndarray): Confusion matrix
        class_names (list): List of class names
    
    Returns:
        matplotlib.figure.Figure: Figure containing the plot
    """
    setup_plot_style()
    
    # Create figure
    fig, ax = plt.subplots()
    
    # Plot confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=ax)
    
    # Add title and labels
    ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=14)
    ax.set_ylabel('True Label', fontsize=14)
    
    fig.tight_layout()
    return fig


def plot_performance_metrics(metrics):
    """
    Plot performance metrics for a strategy.
    
    Args:
        metrics (dict): Dictionary of performance metrics
    
    Returns:
        matplotlib.figure.Figure: Figure containing the plot
    """
    setup_plot_style()
    
    # Define metrics to plot
    plot_metrics = [
        'Annual Return', 'Annual Volatility', 'Sharpe Ratio', 
        'Max Drawdown', 'Win Rate', 'Profit Factor'
    ]
    
    # Filter metrics
    metrics_to_plot = {k: v for k, v in metrics.items() if k in plot_metrics}
    
    # Create figure
    fig, ax = plt.subplots()
    
    # Create bar plot
    bars = ax.bar(metrics_to_plot.keys(), metrics_to_plot.values())
    
    # Color bars based on values (green for positive, red for negative)
    for i, bar in enumerate(bars):
        value = list(metrics_to_plot.values())[i]
        if isinstance(value, (int, float)):
            color = 'green' if value >= 0 else 'red'
            bar.set_color(color)
    
    # Add title and labels
    ax.set_title('Strategy Performance Metrics', fontsize=16, fontweight='bold')
    ax.set_ylabel('Value', fontsize=14)
    
    # Add value labels on top of bars
    for i, bar in enumerate(bars):
        value = list(metrics_to_plot.values())[i]
        if isinstance(value, (int, float)):
            ax.text(i, value, f'{value:.2f}', ha='center', va='bottom')
    
    # Rotate x labels for better readability
    plt.xticks(rotation=45, ha='right')
    
    fig.tight_layout()
    return fig