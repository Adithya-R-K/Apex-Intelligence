# 📈 APEX Intelligence — Stock Prediction Engine

> **ML-Powered Stock Analysis & Forecasting Platform** · v2.0  
> A production-grade, interactive financial analytics dashboard built with Streamlit, combining classical machine learning, deep learning, and technical analysis to forecast equity prices in real time.

---

## 🧭 Project Overview

**APEX Intelligence** is a full-stack financial analytics application that enables users to analyze any publicly traded stock and generate price forecasts using a multi-model ML pipeline.

**Problem it solves:** Retail investors and finance students lack accessible tools that combine technical analysis, fundamental data, and machine learning predictions in a single, interpretable interface. APEX bridges that gap with an intuitive UI that requires no coding knowledge to operate.

**Key capabilities:**
- Fetch live and historical OHLCV data directly from Yahoo Finance
- Compute 10+ technical indicators (RSI, MACD, Bollinger Bands, Moving Averages)
- Train and compare up to 6 ML/DL models on engineered features
- Visualize predictions, residuals, and model performance in interactive charts
- Generate buy/sell/hold signals backed by quantitative risk metrics

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **UI Framework** | [Streamlit](https://streamlit.io/) |
| **Data Source** | [yfinance](https://github.com/ranaroussi/yfinance) (Yahoo Finance API) |
| **Data Manipulation** | [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/) |
| **Visualization** | [Plotly](https://plotly.com/python/) (candlestick, scatter, bar, radar, gauge, heatmap) |
| **ML Models** | [scikit-learn](https://scikit-learn.org/) — LinearRegression, SVR, RandomForestRegressor |
| **Gradient Boosting** | [XGBoost](https://xgboost.readthedocs.io/) |
| **Deep Learning** | [TensorFlow / Keras](https://www.tensorflow.org/) — LSTM |
| **Preprocessing** | `sklearn.preprocessing.MinMaxScaler` |
| **Metrics** | `sklearn.metrics` — MAE, MSE (→ RMSE), MAPE |
| **Styling** | Custom CSS (Orbitron, Rajdhani, Space Mono fonts via Google Fonts) |
| **Language** | Python 3.9+ |

---

## 📂 Project Structure

```
apex-stock-intelligence/
│
├── app.py                        # Main application entry point (all modules in one file)
│
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
│
└── assets/                       # (optional) Static assets / screenshots
    └── preview.png
```

> **Note:** The entire application is implemented in a single Python module (`app.py`), organized into clearly separated logical sections:

| Section | Lines (approx.) | Responsibility |
|---|---|---|
| `Page Config & CSS` | 1–112 | Streamlit layout, global dark-theme styling |
| `Plot Helpers` | 113–163 | Shared Plotly layout factory, color utilities |
| `UI Helpers` | 164–193 | Reusable Streamlit component renderers |
| `Data & Feature Engineering` | 196–281 | Yahoo Finance fetch, indicator computation, dataset assembly |
| `ML Training` | 284–352 | Model registry, LSTM builder, ensemble aggregator, metric computation |
| `Chart Builders` | 355–650 | All Plotly figure factories (candle, BB, RSI, MACD, correlation, radar, etc.) |
| `Sidebar` | 653–704 | Control panel rendering, user input collection |
| `Main / Tab Routing` | 707–1265 | Orchestration — tabs: Charts, Analysis, Predictions, Performance, Insights |

---

## 🏗️ Architecture Diagram

```mermaid
flowchart TD
    %% ── User Input Layer ──────────────────────────────────────
    A([👤 User]) -->|Ticker Symbol\nPeriod / Model Selection| B[Streamlit Sidebar\nControl Panel]

    %% ── Data Ingestion ────────────────────────────────────────
    B -->|Trigger RUN ANALYSIS| C[fetch_stock_data\nyfinance · OHLCV + Company Info]
    B --> D[fetch_fundamentals\nyfinance · PE / PB / Beta / Div Yield]

    C --> E[(Raw OHLCV\nDataFrame)]
    D --> F[(Fundamentals\nDict)]

    %% ── Feature Engineering ───────────────────────────────────
    E --> G[feature_engineering]
    F --> G

    G --> G1[MA 50 / MA 200]
    G --> G2[RSI · 14-period]
    G --> G3[MACD / Signal Line]
    G --> G4[Bollinger Bands]
    G --> G5[Volatility · 30d Std]
    G --> G6[Lag Features Close-1 / Close-2]
    G --> G7[Volume MA · 20d]

    G1 & G2 & G3 & G4 & G5 & G6 & G7 --> H[(Engineered\nFeature Matrix)]

    %% ── Train / Test Split ────────────────────────────────────
    H --> I[split_data\n80 / 20 · no shuffle]
    I --> J[X_train / y_train]
    I --> K[X_test / y_test]

    %% ── ML Pipeline ───────────────────────────────────────────
    J & K --> L{Model Registry}

    L -->|sklearn| M1[Linear Regression]
    L -->|sklearn| M2[SVR  RBF Kernel]
    L -->|sklearn| M3[Random Forest\n100 estimators]
    L -->|XGBoost| M4[XGBRegressor\n100 rounds]
    L -->|Keras| M5[LSTM\n2 layers · Dropout 0.2\n50 epochs]

    M1 & M2 & M3 & M4 & M5 -->|predictions| N[Ensemble\nMean Average]

    %% ── Metric Evaluation ─────────────────────────────────────
    M1 & M2 & M3 & M4 & M5 & N --> O[get_metrics\nMAE · RMSE · MAPE]

    %% ── Visualisation & UI Tabs ───────────────────────────────
    O --> P{Streamlit Tabs}

    H --> P

    P --> T1[📉 CHARTS\nCandlestick · BB · RSI · MACD]
    P --> T2[🔬 ANALYSIS\nCorrelation · Feature Importance\nRaw Data]
    P --> T3[🤖 PREDICTIONS\nPrediction Chart · Error Histograms]
    P --> T4[📊 PERFORMANCE\nMetric Table · Radar · Residuals]
    P --> T5[💡 INSIGHTS\nBuy/Sell/Hold · Risk · Forecast\nDrawdown · Volatility History]

    T1 & T2 & T3 & T4 & T5 --> A
```

---

## ⚙️ Workflow Explanation

1. **User Configuration** — The user enters a stock ticker (e.g., `AAPL`), selects a historical period (1–5 years), picks ML models, and optionally enables LSTM and Ensemble averaging via the sidebar.

2. **Data Ingestion** — On clicking *Run Analysis*, the app calls `fetch_stock_data()` and `fetch_fundamentals()` via the `yfinance` library. Results are cached for 5 minutes using `@st.cache_data`.

3. **Feature Engineering** — `feature_engineering()` augments the raw OHLCV data with 10 technical indicators: MA-50, MA-200, 30-day rolling volatility, daily returns, RSI (14-period), MACD + signal, Bollinger Bands, two close-price lag features, and 20-day volume moving average. Fundamental ratios (PE, PB, Beta, etc.) are appended as scalar columns.

4. **Dataset Splitting** — `split_data()` selects the feature columns, applies forward/back fill, and performs a chronological 80/20 train-test split (no shuffle to respect time-series ordering).

5. **Model Training** — `train_ml_models()` iterates over a model registry and fits each selected model. `train_lstm()` independently scales features and targets, constructs a two-layer LSTM network, trains for 50 epochs, and inverse-transforms predictions. If enabled, `make_ensemble()` averages all non-LSTM model predictions.

6. **Metric Evaluation** — `get_metrics()` computes MAE, RMSE, and MAPE for each model against the held-out test set. The best model is identified by lowest MAE.

7. **Visualization & Insights** — Results are routed to five interactive Streamlit tabs. The *Insights* tab derives a buy/sell/hold signal from RSI thresholds and MA crossover logic, classifies volatility risk (low/medium/high), and displays a forward price projection from the best-performing model.

---

## ✨ Features

- **Multi-model forecasting** — Linear Regression, SVR, Random Forest, XGBoost, LSTM, and Ensemble Average running simultaneously
- **Live market data** — Real-time OHLCV and fundamental data via Yahoo Finance
- **Technical indicator suite** — RSI, MACD, Bollinger Bands, MA-50/200, Volatility, Lag features
- **Automated buy / sell / hold signals** — Rule-based signals derived from RSI + moving average crossovers + Bollinger Band position
- **Risk classification** — Volatility-driven LOW / MEDIUM / HIGH risk labeling
- **Interactive Plotly charts** — Candlestick, volume, RSI oscillator, MACD histogram, correlation heatmap, radar chart, gauge indicator, drawdown area chart
- **Performance benchmarking** — Side-by-side MAE / RMSE / MAPE table with gradient highlighting; per-model residual statistics
- **Feature importance** — Random Forest–derived feature ranking chart
- **Session state management** — Predictions persist across tab switches within a session
- **Streamlit caching** — 5-minute TTL cache on data fetches to avoid redundant API calls
- **Dark cyberpunk UI** — Fully custom CSS theme with Orbitron / Rajdhani / Space Mono typography

---

## 🚀 Installation & Setup

### Prerequisites

- Python 3.9 or higher
- pip

### 1. Clone the repository

```bash
git clone https://github.com/your-username/apex-stock-intelligence.git
cd apex-stock-intelligence
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### `requirements.txt`

```text
streamlit>=1.35.0
numpy>=1.26.0
pandas>=2.1.0
plotly>=5.20.0
yfinance>=0.2.40
scikit-learn>=1.4.0
xgboost>=2.0.0
tensorflow>=2.15.0
```

> **Note:** TensorFlow is only required if you enable the **LSTM** model. You may omit it if you plan to use classical ML models only.

---

## 🖥️ Usage

### Run the application

```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

### Basic workflow

1. Enter a **ticker symbol** in the sidebar (e.g., `AAPL`, `TSLA`, `NVDA`)
2. Select a **data period** (1y / 2y / 3y / 5y)
3. Choose one or more **ML models**
4. Optionally enable **LSTM** and **Ensemble Average**
5. Click **⚡ RUN ANALYSIS**
6. Navigate through the five tabs to explore charts, predictions, and insights

### Sample output

```
Ticker : AAPL
Period : 2y
Models : Linear Regression, Random Forest, XGBoost, Ensemble

── Best Model ──────────────────────────────────
  Model  : Random Forest
  MAE    : $1.84
  RMSE   : $2.61
  MAPE   : 0.97%

── Forecast ────────────────────────────────────
  Current Price  : $189.30
  Next Predicted : $192.14  (+1.50%)
  Trend          : 📈 INCREASING

── Insights ────────────────────────────────────
  Signal : HOLD
  Risk   : MEDIUM RISK  (Volatility: 0.0187)
  RSI    : 54.3
```

---

## 🔧 Configuration

The application has no external configuration files or environment variables by default. All parameters are controlled through the UI sidebar.

| Parameter | Default | Options |
|---|---|---|
| Ticker Symbol | `AAPL` | Any valid Yahoo Finance ticker |
| Data Period | `2y` | `1y`, `2y`, `3y`, `5y` |
| ML Models | LR, RF, XGBoost | + SVR, LSTM |
| Ensemble Average | Enabled | Toggle |
| Cache TTL | 300 seconds | Hardcoded in `@st.cache_data` |

To change default selections, edit the relevant `st.selectbox`, `st.multiselect`, or `st.text_input` `value` / `default` arguments in `render_sidebar()`.

---

## 🔮 Future Improvements

- **Backtesting engine** — Simulate historical buy/sell strategy performance against a benchmark index
- **Multi-ticker portfolio view** — Analyze and compare a basket of stocks simultaneously
- **Hyperparameter tuning** — Integrate `Optuna` or `GridSearchCV` for automated model optimization
- **LSTM sequence modeling** — Replace the single-timestep LSTM with a proper sliding-window sequence approach for improved temporal learning
- **Sentiment analysis layer** — Incorporate news sentiment scores (via NewsAPI or FinBERT) as additional features
- **Exportable reports** — PDF/CSV export of predictions and performance metrics
- **Authentication & user profiles** — Allow users to save watchlists and model configurations via Streamlit Authenticator
- **Docker containerization** — Provide a `Dockerfile` and `docker-compose.yml` for one-command deployment
- **CI/CD pipeline** — GitHub Actions workflow for linting, testing, and deployment to Streamlit Cloud

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. **Fork** the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Make your changes and add tests where applicable
4. Ensure code follows PEP 8 style guidelines
5. Commit with a descriptive message: `git commit -m "feat: add backtesting module"`
6. Push to your fork: `git push origin feature/your-feature-name`
7. Open a **Pull Request** against the `main` branch

Please open an issue first to discuss significant changes before submitting a PR.

---

## 📄 License

This project is licensed under the **MIT License**.

```
MIT License

Copyright (c) 2024 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
```

---

> ⚠️ **Disclaimer:** APEX Intelligence is built for **educational purposes only**. Forecasts generated by this tool do not constitute financial advice. Past performance is not indicative of future results. Always conduct your own due diligence before making investment decisions.
