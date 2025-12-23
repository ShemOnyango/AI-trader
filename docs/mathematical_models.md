# Mathematical Foundations of Trading Algorithms

This document outlines the key mathematical concepts used in our trading system. Understanding these concepts is crucial for developing and fine-tuning effective trading strategies.

## Table of Contents

1. [Returns Calculation](#returns-calculation)
2. [Moving Averages](#moving-averages)
3. [Volatility Measures](#volatility-measures)
4. [Risk Metrics](#risk-metrics)
5. [Machine Learning Target Labels](#machine-learning-target-labels)
6. [Time Series Models](#time-series-models)
7. [Trading Signals](#trading-signals)

## Returns Calculation

### Simple Returns
Simple return over a period is calculated as:

$$R_t = \frac{P_t - P_{t-1}}{P_{t-1}}$$

Where:
- $R_t$ is the return at time $t$
- $P_t$ is the price at time $t$
- $P_{t-1}$ is the price at time $t-1$

### Logarithmic Returns
Log returns are calculated as:

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right) = \ln(P_t) - \ln(P_{t-1})$$

Log returns have the advantage of being additive across time periods.

### Cumulative Returns
Cumulative return over a period from $t=0$ to $t=T$ is:

$$R_{cum} = \prod_{t=1}^{T}(1 + R_t) - 1$$

For log returns:

$$r_{cum} = \sum_{t=1}^{T}r_t$$

## Moving Averages

### Simple Moving Average (SMA)
SMA is calculated as the unweighted mean of the previous $n$ data points:

$$SMA_t(n) = \frac{1}{n}\sum_{i=0}^{n-1}P_{t-i}$$

### Exponential Moving Average (EMA)
EMA gives more weight to recent prices:

$$EMA_t = P_t \times \alpha + EMA_{t-1} \times (1 - \alpha)$$

Where $\alpha = \frac{2}{n+1}$ is the smoothing factor, and $n$ is the time period.

## Volatility Measures

### Standard Deviation
The most basic measure of volatility is the standard deviation of returns:

$$\sigma = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(r_i - \bar{r})^2}$$

Where $\bar{r}$ is the mean return.

### Average True Range (ATR)
ATR measures market volatility by decomposing the entire range of an asset price for that period:

$$TR_t = \max[(H_t - L_t), |H_t - C_{t-1}|, |L_t - C_{t-1}|]$$
$$ATR_t(n) = \frac{1}{n}\sum_{i=0}^{n-1}TR_{t-i}$$

Where:
- $H_t$ is the high price at time $t$
- $L_t$ is the low price at time $t$
- $C_{t-1}$ is the close price at time $t-1$

### Bollinger Bands
Bollinger Bands consist of a middle band (the SMA) and two outer bands that are standard deviations away from the middle band:

$$MB_t(n) = SMA_t(n)$$
$$UB_t(n) = MB_t(n) + k \times \sigma_t(n)$$
$$LB_t(n) = MB_t(n) - k \times \sigma_t(n)$$

Where:
- $MB_t(n)$ is the middle band at time $t$
- $UB_t(n)$ is the upper band at time $t$
- $LB_t(n)$ is the lower band at time $t$
- $\sigma_t(n)$ is the standard deviation over $n$ periods
- $k$ is typically set to 2

## Risk Metrics

### Sharpe Ratio
The Sharpe ratio measures the excess return per unit of risk:

$$Sharpe = \frac{E[R_p - R_f]}{\sigma_p}$$

Where:
- $E[R_p - R_f]$ is the expected value of the excess return of the portfolio over the risk-free rate
- $\sigma_p$ is the standard deviation of the portfolio return

### Maximum Drawdown
Maximum drawdown measures the largest percentage drop from a peak to a trough:

$$MDD = \min_{t \in (0,T)}\left(\frac{P_t - \max_{s \in (0,t)}P_s}{\max_{s \in (0,t)}P_s}\right)$$

### Value at Risk (VaR)
VaR estimates the maximum loss expected over a given time horizon at a specific confidence level:

For a normal distribution of returns, the VaR at confidence level $\alpha$ is:

$$VaR_{\alpha} = \mu + \sigma \times z_{\alpha}$$

Where $z_{\alpha}$ is the z-score at confidence level $\alpha$.

## Machine Learning Target Labels

### Binary Classification Labels
For predicting price direction:

$$y_t = \begin{cases}
1, & \text{if } P_{t+1} > P_t \\
0, & \text{otherwise}
\end{cases}$$

### Multi-class Classification Labels
For predicting price movement categories:

$$y_t = \begin{cases}
2, & \text{if } R_{t+1} > \theta_{up} \\
1, & \text{if } \theta_{down} \leq R_{t+1} \leq \theta_{up} \\
0, & \text{if } R_{t+1} < \theta_{down}
\end{cases}$$

Where $\theta_{up}$ and $\theta_{down}$ are thresholds defining significant movements.

### Regression Labels
For predicting actual returns:

$$y_t = R_{t+1}$$

## Time Series Models

### ARIMA (AutoRegressive Integrated Moving Average)
ARIMA(p,d,q) model is defined as:

$$\phi(B)(1-B)^d X_t = \theta(B)\varepsilon_t$$

Where:
- $\phi(B)$ is the AR polynomial of order p
- $(1-B)^d$ is the differencing operator of order d
- $\theta(B)$ is the MA polynomial of order q
- $\varepsilon_t$ is white noise

### GARCH (Generalized AutoRegressive Conditional Heteroskedasticity)
GARCH(p,q) model for variance:

$$\sigma_t^2 = \omega + \sum_{i=1}^{p}\alpha_i\varepsilon_{t-i}^2 + \sum_{j=1}^{q}\beta_j\sigma_{t-j}^2$$

Where:
- $\sigma_t^2$ is the conditional variance at time $t$
- $\varepsilon_t$ is the residual at time $t$
- $\omega, \alpha_i, \beta_j$ are parameters to be estimated

## Trading Signals

### Relative Strength Index (RSI)
RSI measures the magnitude of recent price changes to evaluate overbought or oversold conditions:

$$RSI = 100 - \frac{100}{1 + RS}$$

Where $RS = \frac{Average\ Gain}{Average\ Loss}$ over a specified period (typically 14 days).

### Moving Average Convergence Divergence (MACD)
MACD is calculated by subtracting the 26-period EMA from the 12-period EMA:

$$MACD = EMA_{12} - EMA_{26}$$

The signal line is typically a 9-period EMA of the MACD:

$$Signal = EMA_9(MACD)$$

### Ichimoku Cloud
The Ichimoku Cloud consists of five lines:
1. Tenkan-sen (Conversion Line): $(9-period\ high + 9-period\ low) / 2$
2. Kijun-sen (Base Line): $(26-period\ high + 26-period\ low) / 2$
3. Senkou Span A (Leading Span A): $(Tenkan-sen + Kijun-sen) / 2$ (plotted 26 periods ahead)
4. Senkou Span B (Leading Span B): $(52-period\ high + 52-period\ low) / 2$ (plotted 26 periods ahead)
5. Chikou Span (Lagging Span): Close price plotted 26 periods behind