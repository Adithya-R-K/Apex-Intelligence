import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
import warnings
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG  ← must be the very first Streamlit call
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="APEX · Stock Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

/* ── palette ── */
:root{
  --bg0:#030712; --bg1:#080e1c; --bg2:#0d1526;
  --cb:#00c4ff;  --cg:#00ff88; --ca:#ffb800; --cr:#ff3b5c;
  --t0:#e2e8f0;  --t1:#7b90b3; --t2:#3d5273;
  --bdr:rgba(0,196,255,0.13);
}

/* ── shell ── */
.stApp{background:var(--bg0) !important;}
.main .block-container{background:transparent !important;padding-top:1.2rem !important;}

/* ── sidebar ── */
section[data-testid="stSidebar"]{
  background:var(--bg1) !important;
  border-right:1px solid var(--bdr) !important;
}

/* ── metric cards ── */
div[data-testid="metric-container"]{
  background:var(--bg2) !important;
  border:1px solid var(--bdr) !important;
  border-top:2px solid var(--cb) !important;
  border-radius:8px !important;
  padding:14px !important;
}
div[data-testid="stMetricLabel"] > div{
  font-family:'Space Mono',monospace !important;
  font-size:.58rem !important;letter-spacing:.12em !important;
  text-transform:uppercase !important;color:var(--t1) !important;
}
div[data-testid="stMetricValue"] > div{
  font-family:'Orbitron',monospace !important;color:var(--cg) !important;
}

/* ── button ── */
.stButton>button{
  background:linear-gradient(135deg,rgba(0,196,255,.15),rgba(0,255,136,.07)) !important;
  color:var(--cb) !important;
  border:1px solid rgba(0,196,255,.4) !important;
  border-radius:6px !important;
  font-family:'Orbitron',monospace !important;
  font-size:.72rem !important;letter-spacing:.1em !important;
  text-transform:uppercase !important;
}
.stButton>button:hover{box-shadow:0 0 14px rgba(0,196,255,.3) !important;}

/* ── inputs ── */
.stTextInput input{
  background:var(--bg2) !important;border:1px solid var(--bdr) !important;
  border-radius:6px !important;color:var(--t0) !important;
  font-family:'Space Mono',monospace !important;
}
div[data-baseweb="select"]>div:first-child{
  background:var(--bg2) !important;border-color:var(--bdr) !important;
}

/* ── tabs ── */
div[data-baseweb="tab-list"]{
  background:var(--bg2) !important;
  border-bottom:1px solid var(--bdr) !important;
}
button[data-baseweb="tab"]{
  font-family:'Orbitron',monospace !important;font-size:.62rem !important;
  letter-spacing:.1em !important;color:var(--t1) !important;
  background:transparent !important;
}
button[data-baseweb="tab"][aria-selected="true"]{
  color:var(--cb) !important;border-bottom:2px solid var(--cb) !important;
}

/* ── misc ── */
hr{border-color:var(--bdr) !important;}
::-webkit-scrollbar{width:4px;height:4px}
::-webkit-scrollbar-track{background:var(--bg0)}
::-webkit-scrollbar-thumb{background:var(--cb);border-radius:2px}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  PLOTLY BASE LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
_XAXIS_STYLE = dict(
    gridcolor="rgba(0,196,255,.07)",
    linecolor="rgba(0,196,255,.15)",
    zerolinecolor="rgba(0,196,255,.08)",
)
_YAXIS_STYLE = dict(
    gridcolor="rgba(0,196,255,.07)",
    linecolor="rgba(0,196,255,.15)",
    zerolinecolor="rgba(0,196,255,.08)",
)

def dark_layout(title="", height=420, extra=None):
    layout = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#080e1c",
        font=dict(family="Rajdhani,sans-serif", color="#7b90b3", size=11),
        xaxis=_XAXIS_STYLE,
        yaxis=_YAXIS_STYLE,
        margin=dict(l=55, r=20, t=44, b=42),
        hovermode="x unified",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#7b90b3", size=11)),
        height=height,
    )
    if title:
        layout["title"] = title
    if extra:
        layout.update(extra)
    return layout


MODEL_COLORS = {
    "Linear Regression": "#00c4ff",
    "SVR":               "#ff3b5c",
    "Random Forest":     "#00ff88",
    "XGBoost":           "#ffb800",
    "LSTM":              "#bf5af2",
    "Ensemble":          "#ffffff",
}

# ─────────────────────────────────────────────────────────────────────────────
#  COLOUR HELPER  — convert "#rrggbb" → "rgba(r,g,b,a)"
# ─────────────────────────────────────────────────────────────────────────────
def hex_to_rgba(hex_color: str, alpha: float = 1.0) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ─────────────────────────────────────────────────────────────────────────────
#  UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def section_header(title, subtitle=""):
    sub = (f'<div style="font-family:Space Mono,monospace;font-size:.57rem;'
           f'color:#3d5273;letter-spacing:.13em;margin-top:3px">{subtitle}</div>') if subtitle else ""
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:12px;margin:22px 0 12px">
      <span style="font-family:Orbitron,monospace;font-size:.57rem;
            color:#00c4ff;letter-spacing:.2em">▸</span>
      <div>
        <div style="font-family:Orbitron,monospace;font-size:.8rem;font-weight:700;
             letter-spacing:.12em;color:#e2e8f0">{title}</div>{sub}
      </div>
      <div style="flex:1;height:1px;
           background:linear-gradient(90deg,rgba(0,196,255,.22),transparent)"></div>
    </div>""", unsafe_allow_html=True)


def stat_card(label, value, color="#00c4ff"):
    st.markdown(f"""
    <div style="background:#0d1526;border:1px solid rgba(0,196,255,.12);
         border-left:3px solid {color};border-radius:6px;
         padding:11px 14px;margin-bottom:8px">
      <div style="font-family:Space Mono,monospace;font-size:.52rem;color:#7b90b3;
           letter-spacing:.14em;text-transform:uppercase;margin-bottom:4px">{label}</div>
      <div style="font-family:Orbitron,monospace;font-size:1rem;
           font-weight:700;color:{color}">{value}</div>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  DATA & FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def fetch_stock_data(ticker, period):
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        if df.empty:
            return None, None
        info = stock.info
        details = {
            "Company Name": info.get("longName", ticker),
            "Market Cap":   info.get("marketCap"),
            "52W High":     info.get("fiftyTwoWeekHigh"),
            "52W Low":      info.get("fiftyTwoWeekLow"),
            "Live Price":   info.get("currentPrice", float(df["Close"].iloc[-1])),
            "Sector":       info.get("sector", "N/A"),
            "Industry":     info.get("industry", "N/A"),
            "Exchange":     info.get("exchange", "N/A"),
        }
        return df, details
    except Exception as e:
        st.error(f"Data fetch error: {e}")
        return None, None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_fundamentals(ticker):
    try:
        info = yf.Ticker(ticker).info
        raw = {
            "PE Ratio":  info.get("forwardPE"),
            "PEG Ratio": info.get("pegRatio"),
            "PB Ratio":  info.get("priceToBook"),
            "Div Yield": info.get("dividendYield"),
            "Beta":      info.get("beta"),
        }
        return {k: (v if v is not None else np.nan) for k, v in raw.items()}
    except Exception:
        return {}


def compute_rsi(s, period=14):
    d = s.diff()
    gain = d.where(d > 0, 0).rolling(period).mean()
    loss = (-d.where(d < 0, 0)).rolling(period).mean()
    rs   = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def compute_macd(s):
    macd = s.ewm(span=12, adjust=False).mean() - s.ewm(span=26, adjust=False).mean()
    return macd, macd.ewm(span=9, adjust=False).mean()


def compute_bb(s, w=20):
    rm = s.rolling(w).mean()
    rs = s.rolling(w).std()
    return rm + 2 * rs, rm - 2 * rs


def feature_engineering(df, fundamentals):
    df = df.copy()
    df["MA_50"]      = df["Close"].rolling(min(50,  len(df))).mean()
    df["MA_200"]     = df["Close"].rolling(min(200, len(df))).mean()
    df["Volatility"] = df["Close"].pct_change().rolling(30).std()
    df["Returns"]    = df["Close"].pct_change()
    df["RSI"]        = compute_rsi(df["Close"])
    df["MACD"], df["Signal"] = compute_macd(df["Close"])
    df["Upper_BB"], df["Lower_BB"] = compute_bb(df["Close"])
    df["Close_Lag1"] = df["Close"].shift(1)
    df["Close_Lag2"] = df["Close"].shift(2)
    df["Volume_MA"]  = df["Volume"].rolling(20).mean()
    for k, v in fundamentals.items():
        df[k.replace(" ", "_")] = v if pd.notna(v) else 0
    return df.dropna()


def split_data(df):
    base = ["Open","High","Low","Volume","MA_50","MA_200","Volatility","Returns",
            "RSI","MACD","Signal","Close_Lag1","Close_Lag2","Volume_MA"]
    fund = ["PE_Ratio","PEG_Ratio","PB_Ratio","Div_Yield","Beta"]
    cols = [c for c in base + fund if c in df.columns]
    X    = df[cols].ffill().bfill()
    return train_test_split(X, df["Close"], test_size=0.2, random_state=42, shuffle=False)


# ─────────────────────────────────────────────────────────────────────────────
#  ML TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def train_ml_models(X_tr, y_tr, X_te, selected):
    registry = {
        "Linear Regression": LinearRegression(),
        "SVR":  SVR(kernel="rbf", C=100, gamma="scale"),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1,
                                max_depth=5, random_state=42, verbosity=0),
    }
    results, bar, status = {}, st.progress(0), st.empty()
    total = len(selected)
    for i, name in enumerate(selected):
        if name not in registry:
            continue
        status.markdown(
            f"<span style='font-family:Space Mono;font-size:.72rem;"
            f"color:#00c4ff'>▶ Training {name}…</span>",
            unsafe_allow_html=True)
        try:
            registry[name].fit(X_tr, y_tr)
            results[name] = registry[name].predict(X_te)
        except Exception as e:
            st.warning(f"{name}: {e}")
        bar.progress((i + 1) / total)
    bar.empty(); status.empty()
    return results


def train_lstm(X_tr, y_tr, X_te):
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Input as KInput

        sx  = MinMaxScaler()
        Xtr = sx.fit_transform(X_tr)
        Xte = sx.transform(X_te)
        sy  = MinMaxScaler()
        ytr = sy.fit_transform(y_tr.values.reshape(-1, 1)).ravel()

        model = Sequential([
            KInput(shape=(1, Xtr.shape[1])),
            LSTM(50, return_sequences=True), Dropout(0.2),
            LSTM(50),                        Dropout(0.2),
            Dense(25, activation="relu"),    Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(Xtr.reshape(-1, 1, Xtr.shape[1]), ytr,
                  epochs=50, batch_size=32, validation_split=0.1, verbose=0)
        return sy.inverse_transform(
            model.predict(Xte.reshape(-1, 1, Xte.shape[1]))).ravel()
    except Exception as e:
        st.warning(f"LSTM: {e}")
        return np.full(len(X_te), float(y_tr.mean()))


def make_ensemble(preds):
    base = {k: v for k, v in preds.items() if k not in ("LSTM", "Ensemble")}
    return np.mean(list(base.values()), axis=0) if base else np.zeros(
        len(next(iter(preds.values()))))


def get_metrics(y_true, y_pred):
    return {
        "MAE":  float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": float(np.mean(np.abs((y_true.values - y_pred) / y_true.values)) * 100),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  CHART BUILDERS
# ─────────────────────────────────────────────────────────────────────────────
def fig_candle(df, ticker):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.72, 0.28], vertical_spacing=0.02)
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        increasing_line_color="#00ff88", decreasing_line_color="#ff3b5c",
        name="OHLC"), row=1, col=1)
    for col, name, color, dash in [
        ("MA_50",  "MA 50",  "#00c4ff", "dot"),
        ("MA_200", "MA 200", "#ffb800", "dash"),
    ]:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col], name=name,
                line=dict(color=color, width=1.2, dash=dash)), row=1, col=1)
    vol_c = ["#00ff88" if df["Close"].iloc[i] >= df["Open"].iloc[i]
             else "#ff3b5c" for i in range(len(df))]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                         marker_color=vol_c, opacity=0.5), row=2, col=1)
    fig.update_layout(**dark_layout(f"<b>{ticker}</b> · Candlestick & Volume", height=520))
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def fig_bb(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Upper_BB"], name="Upper BB",
                             line=dict(color="rgba(255,59,92,.5)", width=1)))
    fig.add_trace(go.Scatter(x=df.index, y=df["Lower_BB"], name="Lower BB",
                             fill="tonexty", fillcolor="rgba(0,196,255,.05)",
                             line=dict(color="rgba(0,196,255,.5)", width=1)))
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close",
                             line=dict(color="#00ff88", width=2)))
    fig.update_layout(**dark_layout(f"<b>{ticker}</b> · Bollinger Bands", height=380))
    return fig


def fig_rsi(df, ticker):
    fig = go.Figure()
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(255,59,92,.07)", line_width=0)
    fig.add_hrect(y0=0,  y1=30,  fillcolor="rgba(0,255,136,.07)", line_width=0)
    fig.add_hline(y=70, line_dash="dot", line_color="rgba(255,59,92,.5)")
    fig.add_hline(y=30, line_dash="dot", line_color="rgba(0,255,136,.5)")
    fig.add_hline(y=50, line_dash="dot", line_color="rgba(255,255,255,.1)")
    fig.add_trace(go.Scatter(
        x=df.index, y=df["RSI"], name="RSI",
        line=dict(color="#ffb800", width=2),
        fill="tozeroy", fillcolor="rgba(255,184,0,.05)"))
    fig.update_layout(**dark_layout(f"<b>{ticker}</b> · RSI", height=380))
    fig.update_yaxes(range=[0, 100])
    return fig


def fig_macd(df, ticker):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.55, 0.45], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Price",
                             line=dict(color="#00ff88", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                             line=dict(color="#00c4ff", width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["Signal"], name="Signal",
                             line=dict(color="#ffb800", width=1.5)), row=2, col=1)
    hist = df["MACD"] - df["Signal"]
    fig.add_trace(go.Bar(
        x=df.index, y=hist, name="Histogram",
        marker_color=["#00ff88" if v >= 0 else "#ff3b5c" for v in hist],
        opacity=0.55), row=2, col=1)
    fig.update_layout(**dark_layout(f"<b>{ticker}</b> · MACD", height=460))
    return fig


def fig_predictions(y_test, preds, ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_test.index, y=y_test.values, name="Actual",
                             line=dict(color="#ffffff", width=2.5)))
    for name, p in preds.items():
        fig.add_trace(go.Scatter(
            x=y_test.index, y=p, name=name,
            line=dict(color=MODEL_COLORS.get(name, "#aaa"), width=2,
                      dash="dot" if name != "Ensemble" else "solid")))
    fig.update_layout(**dark_layout(f"<b>{ticker}</b> · Predictions vs Actual", height=460))
    return fig


def fig_error_hist(y_test, preds):
    names  = list(preds.keys())
    ncols  = min(3, len(names))
    nrows  = (len(names) + ncols - 1) // ncols
    fig    = make_subplots(rows=nrows, cols=ncols,
                           subplot_titles=[f"{m} – Errors" for m in names])
    for i, (name, p) in enumerate(preds.items()):
        r, c = divmod(i, ncols)
        err  = y_test.values - p
        fig.add_trace(go.Histogram(
            x=err, name=name, nbinsx=30,
            marker_color=MODEL_COLORS.get(name, "#00c4ff"), opacity=0.75),
            row=r+1, col=c+1)
        fig.add_vline(x=0, line_dash="dot", line_color="#ff3b5c", row=r+1, col=c+1)
    fig.update_layout(**dark_layout("Error Distribution by Model",
                                    height=max(320, 220 * nrows)))
    fig.update_layout(showlegend=False)
    return fig


def fig_feature_importance(X_tr, y_tr):
    try:
        m = RandomForestRegressor(n_estimators=60, random_state=42)
        m.fit(X_tr, y_tr)
        imp = pd.Series(m.feature_importances_, index=X_tr.columns).sort_values().tail(12)
        fig = go.Figure(go.Bar(
            x=imp.values, y=imp.index, orientation="h",
            marker=dict(
                color=imp.values,
                colorscale=[[0,"#00c4ff"],[.5,"#00ff88"],[1,"#ffb800"]],
                showscale=False)))
        fig.update_layout(**dark_layout("Feature Importance", height=380))
        return fig
    except Exception:
        return None


def fig_correlation(df):
    cols = [c for c in ["Close","MA_50","MA_200","RSI","MACD",
                         "Volatility","Volume","Returns","Upper_BB","Lower_BB"]
            if c in df.columns]
    corr = df[cols].corr().round(2)
    fig  = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale=[[0,"#ff3b5c"],[.5,"#0a0f1e"],[1,"#00ff88"]],
        zmid=0, text=corr.values, texttemplate="%{text:.2f}",
        textfont=dict(size=9)))
    fig.update_layout(**dark_layout("Feature Correlation Matrix", height=420))
    return fig


def fig_radar(perf):
    keys   = ["MAE", "RMSE", "MAPE"]
    models = list(perf.keys())
    norm = {}
    for k in keys:
        vals = [perf[m][k] for m in models]
        mn, mx = min(vals), max(vals)
        rng = mx - mn if mx != mn else 1
        for m in models:
            norm.setdefault(m, {})[k] = 1 - (perf[m][k] - mn) / rng
    fig = go.Figure()
    for m in models:
        v      = [norm[m][k] for k in keys] + [norm[m][keys[0]]]
        c      = MODEL_COLORS.get(m, "#aaaaaa")
        fill_c = hex_to_rgba(c, alpha=0.09)
        fig.add_trace(go.Scatterpolar(
            r=v,
            theta=keys + [keys[0]],
            name=m,
            fill="toself",
            line_color=c,
            fillcolor=fill_c,
        ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        polar=dict(
            bgcolor="#080e1c",
            radialaxis=dict(range=[0, 1], gridcolor="rgba(0,196,255,.1)"),
            angularaxis=dict(gridcolor="rgba(0,196,255,.1)"),
        ),
        font=dict(family="Rajdhani", color="#7b90b3"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        title="Model Radar  (higher = better)",
        margin=dict(l=60, r=60, t=60, b=40),
        height=420,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  INSIGHTS HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def signal_card(label, explanation, color, icon):
    st.markdown(f"""
    <div style="padding:28px 24px;
         background:linear-gradient(135deg,{color}18,{color}06);
         border:1px solid {color}44;border-top:3px solid {color};
         border-radius:10px;text-align:center;margin-bottom:16px">
      <div style="font-size:2.8rem;margin-bottom:10px;
           filter:drop-shadow(0 0 12px {color}88)">{icon}</div>
      <div style="font-family:Orbitron,monospace;font-size:1.55rem;
           font-weight:900;letter-spacing:.22em;color:{color};
           text-shadow:0 0 20px {color}66;margin-bottom:10px">{label}</div>
      <div style="font-family:Space Mono,monospace;font-size:.63rem;
           color:#7b90b3;letter-spacing:.08em;line-height:1.9">
        {explanation}
      </div>
    </div>""", unsafe_allow_html=True)


def gauge_chart(value, title, min_val=0, max_val=100, color="#00c4ff"):
    """Render a simple gauge using a Plotly indicator."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title=dict(text=title, font=dict(family="Orbitron", color="#7b90b3", size=11)),
        number=dict(font=dict(family="Orbitron", color=color, size=22)),
        gauge=dict(
            axis=dict(range=[min_val, max_val],
                      tickcolor="#3d5273",
                      tickfont=dict(color="#3d5273", size=9)),
            bar=dict(color=color, thickness=0.25),
            bgcolor="#080e1c",
            borderwidth=1,
            bordercolor="rgba(0,196,255,.15)",
            steps=[
                dict(range=[min_val, max_val * 0.33], color="rgba(0,255,136,.06)"),
                dict(range=[max_val * 0.33, max_val * 0.66], color="rgba(255,184,0,.06)"),
                dict(range=[max_val * 0.66, max_val], color="rgba(255,59,92,.06)"),
            ],
            threshold=dict(line=dict(color=color, width=2), thickness=0.75, value=value),
        )
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Rajdhani", color="#7b90b3"),
        margin=dict(l=20, r=20, t=40, b=20),
        height=200,
    )
    return fig


def fig_drawdown(df_feat):
    closes   = df_feat["Close"]
    roll_max = closes.cummax()
    drawdown = ((closes - roll_max) / roll_max) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_feat.index, y=drawdown,
        fill="tozeroy",
        fillcolor="rgba(255,59,92,.10)",
        line=dict(color="#ff3b5c", width=1.5),
        name="Drawdown %",
        hovertemplate="%{y:.2f}%<extra></extra>",
    ))
    fig.update_layout(**dark_layout("Max Drawdown Over Time (%)", height=230))
    fig.update_yaxes(ticksuffix="%")
    return fig, float(drawdown.min())


def fig_volatility_history(df_feat):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_feat.index, y=df_feat["Volatility"],
        fill="tozeroy",
        fillcolor="rgba(0,196,255,.07)",
        line=dict(color="#00c4ff", width=1.5),
        name="Volatility",
        hovertemplate="%{y:.4f}<extra></extra>",
    ))
    fig.add_hline(y=0.01, line_dash="dot", line_color="rgba(0,255,136,.5)",
                  annotation_text="LOW", annotation_font_color="#00ff88",
                  annotation_font_size=9)
    fig.add_hline(y=0.03, line_dash="dot", line_color="rgba(255,59,92,.5)",
                  annotation_text="HIGH", annotation_font_color="#ff3b5c",
                  annotation_font_size=9)
    fig.update_layout(**dark_layout("Volatility History", height=230))
    return fig


def fig_forecast_comparison(y_test, preds):
    """Bar chart: last predicted price per model vs actual."""
    curr_price = float(y_test.values[-1])
    names, vals, colors = [], [], []
    for name, p in preds.items():
        names.append(name)
        vals.append(float(p[-1]))
        colors.append(MODEL_COLORS.get(name, "#00c4ff"))
    names.append("ACTUAL")
    vals.append(curr_price)
    colors.append("#ffffff")

    fig = go.Figure(go.Bar(
        x=names, y=vals,
        marker_color=colors,
        opacity=0.82,
        text=[f"${v:.2f}" for v in vals],
        textposition="outside",
        textfont=dict(family="Space Mono", size=9, color="#e2e8f0"),
    ))
    fig.add_hline(y=curr_price, line_dash="dash",
                  line_color="rgba(255,255,255,.35)",
                  annotation_text=f"Actual ${curr_price:.2f}",
                  annotation_font_color="#e2e8f0", annotation_font_size=9)
    fig.update_layout(**dark_layout("Model Forecast vs Actual (Last Test Point)", height=320))
    fig.update_yaxes(tickprefix="$")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="padding:18px 0 10px;text-align:center">
          <div style="font-family:Orbitron,monospace;font-size:.88rem;font-weight:900;
               letter-spacing:.18em;background:linear-gradient(90deg,#00c4ff,#00ff88);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent">
               CONTROL PANEL</div>
          <div style="font-family:Space Mono,monospace;font-size:.5rem;
               color:#3d5273;letter-spacing:.14em;margin-top:4px">
               ANALYSIS PARAMETERS</div>
        </div>""", unsafe_allow_html=True)
        st.divider()

        st.caption("TICKER SYMBOL")
        ticker = st.text_input(
            "Ticker Symbol", value="AAPL",
            label_visibility="collapsed", placeholder="e.g. AAPL, TSLA, MSFT")

        st.caption("DATA PERIOD")
        period = st.selectbox(
            "Data Period", ["1y","2y","3y","5y"],
            index=1, label_visibility="collapsed")

        st.divider()
        st.caption("ML MODELS")
        models_sel = st.multiselect(
            "ML Models",
            ["Linear Regression","SVR","Random Forest","XGBoost"],
            default=["Linear Regression","Random Forest","XGBoost"],
            label_visibility="collapsed")

        use_lstm     = st.checkbox("Include LSTM  (slower)", value=False)
        use_ensemble = st.checkbox("Ensemble Average",        value=True)

        st.divider()
        run = st.button("⚡  RUN ANALYSIS", use_container_width=True)

        st.markdown("""
        <div style="margin-top:18px;padding:10px 12px;
             background:rgba(0,196,255,.04);
             border:1px solid rgba(0,196,255,.1);border-radius:6px">
          <p style="font-family:Space Mono,monospace;font-size:.52rem;
             color:#3d5273;letter-spacing:.09em;line-height:1.9;margin:0">
            ⚠ Educational use only.<br>Not financial advice.
          </p>
        </div>""", unsafe_allow_html=True)

    return ticker.strip().upper(), period, models_sel, use_lstm, use_ensemble, run


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    st.markdown("""
    <div style="display:flex;align-items:center;gap:18px;
         padding:18px 0 14px;border-bottom:1px solid rgba(0,196,255,.13);
         margin-bottom:22px">
      <div style="width:44px;height:44px;
           background:linear-gradient(135deg,rgba(0,196,255,.18),rgba(0,255,136,.1));
           border:1px solid rgba(0,196,255,.4);border-radius:10px;
           display:flex;align-items:center;justify-content:center;font-size:20px">📈</div>
      <div>
        <div style="font-family:Orbitron,monospace;font-size:1.5rem;font-weight:900;
             letter-spacing:.14em;background:linear-gradient(90deg,#00c4ff,#00ff88);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent;
             line-height:1.1">APEX INTELLIGENCE</div>
        <div style="font-family:Space Mono,monospace;font-size:.53rem;
             color:#3d5273;letter-spacing:.18em;margin-top:3px">
          STOCK PREDICTION ENGINE · ML POWERED · v2.0</div>
      </div>
      <div style="margin-left:auto;text-align:right">
        <div style="font-family:Space Mono,monospace;font-size:.5rem;
             color:#3d5273;letter-spacing:.12em">SYSTEM STATUS</div>
        <div style="display:flex;align-items:center;gap:6px;
             justify-content:flex-end;margin-top:4px">
          <div style="width:7px;height:7px;border-radius:50%;
               background:#00ff88;box-shadow:0 0 8px #00ff88"></div>
          <span style="font-family:Orbitron,monospace;font-size:.58rem;
                color:#00ff88;letter-spacing:.1em">ONLINE</span>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    ticker, period, models_sel, use_lstm, use_ensemble, run = render_sidebar()

    # ── Landing screen ────────────────────────────────────────────────────────
    if not run:
        st.markdown("""
        <div style="text-align:center;padding:65px 20px;
             border:1px solid rgba(0,196,255,.09);border-radius:12px;
             background:rgba(13,21,38,.35);margin-top:10px">
          <div style="font-size:2.6rem;margin-bottom:16px">📊</div>
          <div style="font-family:Orbitron,monospace;font-size:.95rem;font-weight:700;
               letter-spacing:.14em;background:linear-gradient(90deg,#00c4ff,#00ff88);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;
               margin-bottom:12px">AWAITING ANALYSIS TARGET</div>
          <div style="font-family:Space Mono,monospace;font-size:.63rem;
               color:#3d5273;letter-spacing:.1em;line-height:2.1">
            Enter a ticker symbol in the sidebar<br>
            Configure model parameters<br>
            Press RUN ANALYSIS to begin
          </div>
        </div>""", unsafe_allow_html=True)
        st.markdown(
            "<p style='font-family:Space Mono;font-size:.57rem;color:#3d5273;"
            "letter-spacing:.15em;text-align:center;margin-top:16px'>"
            "POPULAR TICKERS</p>", unsafe_allow_html=True)
        for col, t in zip(st.columns(6), ["AAPL","TSLA","MSFT","GOOGL","NVDA","AMZN"]):
            with col:
                st.markdown(
                    f"<div style='text-align:center;padding:9px;background:#0d1526;"
                    f"border:1px solid rgba(0,196,255,.12);border-radius:6px;"
                    f"font-family:Orbitron,monospace;font-size:.6rem;"
                    f"letter-spacing:.1em;color:#00c4ff'>{t}</div>",
                    unsafe_allow_html=True)
        return

    # ── Validation ────────────────────────────────────────────────────────────
    if not ticker:
        st.error("Please enter a ticker symbol."); return
    if not models_sel and not use_lstm:
        st.error("Please select at least one model."); return

    # ── Fetch data ────────────────────────────────────────────────────────────
    with st.spinner(f"Fetching market data for **{ticker}**…"):
        df, details = fetch_stock_data(ticker, period)

    if df is None or df.empty:
        st.error(f"No data found for **{ticker}**. Please check the ticker symbol."); return

    fundamentals = fetch_fundamentals(ticker)

    # ── Company overview ──────────────────────────────────────────────────────
    section_header("COMPANY OVERVIEW", f"{ticker} · Market Intelligence")
    st.markdown(f"""
    <div style="padding:16px 20px;
         background:linear-gradient(135deg,rgba(0,196,255,.06),rgba(0,255,136,.03));
         border:1px solid rgba(0,196,255,.15);border-radius:10px;margin-bottom:16px">
      <div style="font-family:Orbitron,monospace;font-size:1.15rem;font-weight:700;
           color:#e2e8f0;letter-spacing:.05em">{details.get('Company Name', ticker)}</div>
      <div style="font-family:Space Mono,monospace;font-size:.58rem;
           color:#3d5273;letter-spacing:.13em;margin-top:4px">
        {details.get('Sector','N/A')} · {details.get('Industry','N/A')} · {details.get('Exchange','N/A')}
      </div>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    lp = details.get("Live Price")
    mc = details.get("Market Cap")
    h  = details.get("52W High")
    l  = details.get("52W Low")
    with c1: st.metric("LIVE PRICE", f"${lp:.2f}"      if isinstance(lp,(int,float)) else "N/A")
    with c2: st.metric("MARKET CAP", f"${mc/1e9:.2f}B"  if isinstance(mc,(int,float)) and mc else "N/A")
    with c3: st.metric("52W HIGH",   f"${h:.2f}"       if isinstance(h,(int,float))  else "N/A")
    with c4: st.metric("52W LOW",    f"${l:.2f}"       if isinstance(l,(int,float))  else "N/A")

    if fundamentals:
        for col, (k, v) in zip(st.columns(len(fundamentals)), fundamentals.items()):
            with col:
                st.metric(k, f"{v:.2f}" if isinstance(v,(int,float)) and pd.notna(v) else "N/A")

    # ── Feature engineering ───────────────────────────────────────────────────
    with st.spinner("Computing technical indicators…"):
        df_feat = feature_engineering(df, fundamentals)
    if len(df_feat) < 50:
        st.warning("⚠ Limited data — results may be unreliable.")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_charts, tab_analysis, tab_predict, tab_perf, tab_insights = st.tabs([
        "📉  CHARTS", "🔬  ANALYSIS", "🤖  PREDICTIONS", "📊  PERFORMANCE", "💡  INSIGHTS"])

    # ════════════════════════════════════
    #  TAB 1 — CHARTS
    # ════════════════════════════════════
    with tab_charts:
        section_header("CANDLESTICK CHART", "OHLCV · Moving Averages")
        st.plotly_chart(fig_candle(df_feat, ticker), use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            section_header("BOLLINGER BANDS", "Volatility Channel")
            st.plotly_chart(fig_bb(df_feat, ticker), use_container_width=True)
        with col_r:
            section_header("RSI INDICATOR", "Momentum Oscillator")
            st.plotly_chart(fig_rsi(df_feat, ticker), use_container_width=True)

        section_header("MACD", "Trend-Momentum Signal")
        st.plotly_chart(fig_macd(df_feat, ticker), use_container_width=True)

    # ════════════════════════════════════
    #  TAB 2 — ANALYSIS
    # ════════════════════════════════════
    with tab_analysis:
        col_l, col_r = st.columns(2)
        with col_l:
            section_header("CORRELATION MATRIX", "Feature Relationships")
            st.plotly_chart(fig_correlation(df_feat), use_container_width=True)
        with col_r:
            section_header("FEATURE IMPORTANCE", "Random Forest Ranking")
            X_tr0, _, y_tr0, _ = split_data(df_feat)
            fi = fig_feature_importance(X_tr0, y_tr0)
            if fi:
                st.plotly_chart(fi, use_container_width=True)

        section_header("RAW DATA SAMPLE", f"Last 20 rows · {len(df_feat):,} total")
        disp = [c for c in ["Open","High","Low","Close","Volume",
                             "RSI","MACD","MA_50","Volatility"] if c in df_feat.columns]
        st.dataframe(df_feat[disp].tail(20).style.format("{:.2f}"),
                     use_container_width=True, height=300)

    # ════════════════════════════════════
    #  TAB 3 — PREDICTIONS
    # ════════════════════════════════════
    with tab_predict:
        section_header("MODEL TRAINING PIPELINE")
        X_train, X_test, y_train, y_test = split_data(df_feat)

        c1, c2, c3 = st.columns(3)
        with c1: stat_card("TRAINING SAMPLES", f"{len(X_train):,}")
        with c2: stat_card("TEST SAMPLES",     f"{len(X_test):,}",    "#00ff88")
        with c3: stat_card("FEATURES",         f"{X_train.shape[1]}", "#ffb800")

        with st.spinner("Training ML models…"):
            preds = train_ml_models(X_train, y_train, X_test, models_sel)

        if use_lstm and len(X_train) > 50:
            with st.spinner("Training LSTM — please wait…"):
                preds["LSTM"] = train_lstm(X_train, y_train, X_test)

        if use_ensemble and len(preds) > 1:
            preds["Ensemble"] = make_ensemble(preds)

        if not preds:
            st.error("No models trained successfully."); return

        st.session_state["preds"]  = preds
        st.session_state["y_test"] = y_test

        section_header("PREDICTION CHART", "Model Outputs vs Actual Price")
        st.plotly_chart(fig_predictions(y_test, preds, ticker), use_container_width=True)

        section_header("ERROR DISTRIBUTION", "Residual Histograms")
        st.plotly_chart(fig_error_hist(y_test, preds), use_container_width=True)

    # ════════════════════════════════════
    #  TAB 4 — PERFORMANCE
    # ════════════════════════════════════
    with tab_perf:
        if "preds" not in st.session_state:
            st.info("ℹ️ Open the **Predictions** tab first to train the models.")
            return

        preds  = st.session_state["preds"]
        y_test = st.session_state["y_test"]
        perf   = {name: get_metrics(y_test, p) for name, p in preds.items()}

        section_header("PERFORMANCE METRICS", "Quantitative Evaluation")
        mdf = pd.DataFrame(perf).T.round(4)
        mdf.columns = ["MAE ($)","RMSE ($)","MAPE (%)"]
        st.dataframe(
            mdf.style.background_gradient(
                cmap="RdYlGn_r", subset=["MAE ($)","RMSE ($)"]).format("{:.4f}"),
            use_container_width=True)

        best_name, best_m = min(perf.items(), key=lambda x: x[1]["MAE"])
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:14px;padding:14px 18px;margin:14px 0;
             background:linear-gradient(135deg,rgba(0,255,136,.07),rgba(0,196,255,.04));
             border:1px solid rgba(0,255,136,.22);border-radius:8px">
          <div style="font-size:1.4rem">🏆</div>
          <div>
            <div style="font-family:Space Mono,monospace;font-size:.5rem;
                 color:#3d5273;letter-spacing:.15em">BEST MODEL</div>
            <div style="font-family:Orbitron,monospace;font-size:.9rem;
                 font-weight:700;color:#00ff88;margin-top:3px">{best_name}</div>
            <div style="font-family:Space Mono,monospace;font-size:.58rem;
                 color:#7b90b3;margin-top:2px">
              MAE ${best_m['MAE']:.2f} · RMSE ${best_m['RMSE']:.2f} · MAPE {best_m['MAPE']:.2f}%
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        section_header("PERFORMANCE RADAR", "Comparative Evaluation")
        st.plotly_chart(fig_radar(perf), use_container_width=True)

        section_header("ERROR STATISTICS", "Per-Model Residual Summary")
        ecols = st.columns(min(3, len(preds)))
        for i, (name, p) in enumerate(preds.items()):
            errors = y_test.values - p
            color  = MODEL_COLORS.get(name, "#00c4ff")
            with ecols[i % len(ecols)]:
                st.markdown(f"""
                <div style="background:#0d1526;
                     border:1px solid rgba(0,196,255,.1);
                     border-top:2px solid {color};border-radius:6px;
                     padding:13px;margin-bottom:10px">
                  <div style="font-family:Orbitron,monospace;font-size:.6rem;
                       font-weight:700;color:{color};letter-spacing:.1em;
                       margin-bottom:8px">{name}</div>
                  <div style="font-family:Space Mono,monospace;font-size:.6rem;
                       color:#7b90b3;line-height:1.95">
                    Mean&nbsp;<span style="color:#e2e8f0">${errors.mean():.2f}</span><br>
                    Std&nbsp;&nbsp;<span style="color:#e2e8f0">${errors.std():.2f}</span><br>
                    Min&nbsp;&nbsp;<span style="color:#ff3b5c">${errors.min():.2f}</span><br>
                    Max&nbsp;&nbsp;<span style="color:#00ff88">${errors.max():.2f}</span>
                  </div>
                </div>""", unsafe_allow_html=True)

    # ════════════════════════════════════
    #  TAB 5 — INSIGHTS  ✨ NEW
    # ════════════════════════════════════
    with tab_insights:

        # ── derive latest indicators ──────────────────────────────────────────
        latest    = df_feat.iloc[-1]
        rsi_val   = float(latest.get("RSI",      50))
        close_val = float(latest.get("Close",     0))
        ma50_val  = float(latest.get("MA_50",  close_val))
        upper_bb  = float(latest.get("Upper_BB", close_val))
        lower_bb  = float(latest.get("Lower_BB", close_val))
        vol_val   = float(latest.get("Volatility", 0))

        closes    = df_feat["Close"]
        price_fluct = float(((closes.max() - closes.min()) / closes.mean()) * 100)
        roll_max    = closes.cummax()
        drawdown_s  = ((closes - roll_max) / roll_max) * 100
        max_dd      = float(drawdown_s.min())

        # ── risk classification ───────────────────────────────────────────────
        if vol_val < 0.01:
            risk_label, risk_color, risk_icon = "LOW RISK",    "#00ff88", "🟢"
        elif vol_val < 0.03:
            risk_label, risk_color, risk_icon = "MEDIUM RISK", "#ffb800", "🟡"
        else:
            risk_label, risk_color, risk_icon = "HIGH RISK",   "#ff3b5c", "🔴"

        # ── buy / sell / hold logic ───────────────────────────────────────────
        if rsi_val < 30 and close_val < ma50_val:
            sig_label = "BUY"
            sig_color = "#00ff88"
            sig_icon  = "🟢"
            sig_exp   = (f"RSI <b>{rsi_val:.1f}</b> is oversold (&lt; 30) and "
                         f"price <b>${close_val:.2f}</b> is trading below "
                         f"MA-50 <b>${ma50_val:.2f}</b>. Stock appears undervalued — "
                         f"potential entry opportunity.")
        elif rsi_val > 70 and close_val > upper_bb:
            sig_label = "SELL"
            sig_color = "#ff3b5c"
            sig_icon  = "🔴"
            sig_exp   = (f"RSI <b>{rsi_val:.1f}</b> is overbought (&gt; 70) and "
                         f"price <b>${close_val:.2f}</b> has broken above "
                         f"Upper BB <b>${upper_bb:.2f}</b>. "
                         f"Momentum may reverse — consider taking profits.")
        else:
            sig_label = "HOLD"
            sig_color = "#ffb800"
            sig_icon  = "🟡"
            sig_exp   = (f"RSI is <b>{rsi_val:.1f}</b> (neutral zone). "
                         f"Price <b>${close_val:.2f}</b> relative to "
                         f"MA-50 <b>${ma50_val:.2f}</b> shows no extreme deviation. "
                         f"Maintain current position and monitor.")

        # ════════════════════════════════
        #  SECTION 1 — SIGNAL + RISK
        # ════════════════════════════════
        section_header("MARKET SIGNAL ENGINE", "Rule-Based Recommendation · Technical Analysis")

        left_col, right_col = st.columns([1, 1], gap="large")

        # ── LEFT: signal card ─────────────────────────────────────────────────
        with left_col:
            signal_card(sig_label, sig_exp, sig_color, sig_icon)

            # indicator mini-table
            st.markdown(f"""
            <div style="background:#0d1526;
                 border:1px solid rgba(0,196,255,.1);border-radius:8px;
                 padding:16px 18px;margin-top:4px">
              <div style="font-family:Orbitron,monospace;font-size:.56rem;
                   letter-spacing:.16em;color:#3d5273;margin-bottom:12px">
                   ▸ SIGNAL INPUTS</div>
              <table style="width:100%;border-collapse:collapse;
                     font-family:Space Mono,monospace;font-size:.63rem">
                <tr style="border-bottom:1px solid rgba(0,196,255,.07)">
                  <td style="color:#7b90b3;padding:6px 0">RSI (14)</td>
                  <td style="color:{'#ff3b5c' if rsi_val > 70 else '#00ff88' if rsi_val < 30 else '#ffb800'};
                       text-align:right;font-weight:700;letter-spacing:.06em">
                       {rsi_val:.1f}</td>
                </tr>
                <tr style="border-bottom:1px solid rgba(0,196,255,.07)">
                  <td style="color:#7b90b3;padding:6px 0">Close Price</td>
                  <td style="color:#e2e8f0;text-align:right">${close_val:.2f}</td>
                </tr>
                <tr style="border-bottom:1px solid rgba(0,196,255,.07)">
                  <td style="color:#7b90b3;padding:6px 0">MA-50</td>
                  <td style="color:#00c4ff;text-align:right">${ma50_val:.2f}</td>
                </tr>
                <tr style="border-bottom:1px solid rgba(0,196,255,.07)">
                  <td style="color:#7b90b3;padding:6px 0">Upper BB</td>
                  <td style="color:#ff3b5c;text-align:right">${upper_bb:.2f}</td>
                </tr>
                <tr>
                  <td style="color:#7b90b3;padding:6px 0">Lower BB</td>
                  <td style="color:#00ff88;text-align:right">${lower_bb:.2f}</td>
                </tr>
              </table>
            </div>""", unsafe_allow_html=True)

        # ── RIGHT: risk panel ─────────────────────────────────────────────────
        with right_col:
            section_header("RISK ANALYSIS", "Volatility · Drawdown · Fluctuation")

            # risk badge
            st.markdown(f"""
            <div style="padding:18px 20px;
                 background:linear-gradient(135deg,{risk_color}14,{risk_color}05);
                 border:1px solid {risk_color}44;border-top:3px solid {risk_color};
                 border-radius:10px;display:flex;align-items:center;
                 gap:16px;margin-bottom:14px">
              <div style="font-size:2.2rem;filter:drop-shadow(0 0 10px {risk_color}88)">
                   {risk_icon}</div>
              <div>
                <div style="font-family:Space Mono,monospace;font-size:.52rem;
                     color:#3d5273;letter-spacing:.14em;margin-bottom:4px">
                     RISK CLASSIFICATION</div>
                <div style="font-family:Orbitron,monospace;font-size:1.1rem;
                     font-weight:900;letter-spacing:.18em;color:{risk_color};
                     text-shadow:0 0 16px {risk_color}55">{risk_label}</div>
              </div>
            </div>""", unsafe_allow_html=True)

            r1, r2, r3 = st.columns(3)
            with r1:
                stat_card("VOLATILITY",   f"{vol_val:.4f}",      "#00c4ff")
            with r2:
                stat_card("PRICE FLUCT.", f"{price_fluct:.2f}%", "#ffb800")
            with r3:
                stat_card("MAX DRAWDOWN", f"{max_dd:.2f}%",      "#ff3b5c")

            # RSI gauge
            st.plotly_chart(gauge_chart(rsi_val, "RSI GAUGE · 0–100",
                                        min_val=0, max_val=100,
                                        color=sig_color),
                            use_container_width=True)

        st.divider()

        # ── drawdown + volatility charts side-by-side ─────────────────────────
        ch1, ch2 = st.columns(2)
        with ch1:
            section_header("DRAWDOWN HISTORY", "Cumulative Loss from Peak")
            dd_fig, _ = fig_drawdown(df_feat)
            st.plotly_chart(dd_fig, use_container_width=True)
        with ch2:
            section_header("VOLATILITY HISTORY", "30-Day Rolling Std Dev of Returns")
            st.plotly_chart(fig_volatility_history(df_feat), use_container_width=True)

        st.divider()

        # ════════════════════════════════
        #  SECTION 2 — FUTURE FORECAST
        # ════════════════════════════════
        section_header("FUTURE FORECAST SUMMARY", "ML-Powered Price Projection")

        if "preds" not in st.session_state or "y_test" not in st.session_state:
            st.markdown("""
            <div style="padding:28px;text-align:center;
                 border:1px solid rgba(255,184,0,.2);border-radius:10px;
                 background:rgba(255,184,0,.04)">
              <div style="font-size:2rem;margin-bottom:10px">⚠️</div>
              <div style="font-family:Orbitron,monospace;font-size:.75rem;
                   color:#ffb800;letter-spacing:.12em;margin-bottom:8px">
                   PREDICTIONS REQUIRED</div>
              <div style="font-family:Space Mono,monospace;font-size:.6rem;
                   color:#3d5273">Open the <b style="color:#00c4ff">Predictions</b> tab
                   first to train the models, then return here.</div>
            </div>""", unsafe_allow_html=True)
        else:
            preds_ins  = st.session_state["preds"]
            y_test_ins = st.session_state["y_test"]
            perf_ins   = {n: get_metrics(y_test_ins, p) for n, p in preds_ins.items()}

            best_ins, best_perf_ins = min(perf_ins.items(), key=lambda x: x[1]["MAE"])
            next_price  = float(preds_ins[best_ins][-1])
            curr_price  = float(y_test_ins.values[-1])
            pct_change  = ((next_price - curr_price) / curr_price) * 100
            trend_up    = next_price > curr_price
            trend_label = "📈  INCREASING" if trend_up else "📉  DECREASING"
            trend_color = "#00ff88"         if trend_up else "#ff3b5c"
            trend_arrow = "▲"              if trend_up else "▼"

            # ── three KPI cards ───────────────────────────────────────────────
            f1, f2, f3 = st.columns(3, gap="large")
            with f1:
                st.markdown(f"""
                <div style="background:#0d1526;
                     border:1px solid rgba(0,196,255,.14);
                     border-top:3px solid #00c4ff;border-radius:10px;
                     padding:22px 20px;text-align:center">
                  <div style="font-family:Space Mono,monospace;font-size:.52rem;
                       color:#3d5273;letter-spacing:.14em;margin-bottom:8px">
                       CURRENT PRICE</div>
                  <div style="font-family:Orbitron,monospace;font-size:1.7rem;
                       font-weight:900;color:#e2e8f0;
                       text-shadow:0 0 18px rgba(0,196,255,.35)">
                       ${curr_price:.2f}</div>
                  <div style="font-family:Space Mono,monospace;font-size:.52rem;
                       color:#3d5273;margin-top:8px">last test sample</div>
                </div>""", unsafe_allow_html=True)

            with f2:
                st.markdown(f"""
                <div style="background:#0d1526;
                     border:1px solid {trend_color}33;
                     border-top:3px solid {trend_color};border-radius:10px;
                     padding:22px 20px;text-align:center">
                  <div style="font-family:Space Mono,monospace;font-size:.52rem;
                       color:#3d5273;letter-spacing:.14em;margin-bottom:8px">
                       NEXT PREDICTED</div>
                  <div style="font-family:Orbitron,monospace;font-size:1.7rem;
                       font-weight:900;color:{trend_color};
                       text-shadow:0 0 18px {trend_color}55">
                       ${next_price:.2f}</div>
                  <div style="font-family:Space Mono,monospace;font-size:.52rem;
                       color:#3d5273;margin-top:8px">via <b style="color:{trend_color}">{best_ins}</b></div>
                </div>""", unsafe_allow_html=True)

            with f3:
                st.markdown(f"""
                <div style="background:#0d1526;
                     border:1px solid {trend_color}33;
                     border-top:3px solid {trend_color};border-radius:10px;
                     padding:22px 20px;text-align:center">
                  <div style="font-family:Space Mono,monospace;font-size:.52rem;
                       color:#3d5273;letter-spacing:.14em;margin-bottom:8px">
                       PROJECTED CHANGE</div>
                  <div style="font-family:Orbitron,monospace;font-size:1.7rem;
                       font-weight:900;color:{trend_color};
                       text-shadow:0 0 18px {trend_color}55">
                       {trend_arrow} {abs(pct_change):.2f}%</div>
                  <div style="font-family:Space Mono,monospace;font-size:.52rem;
                       color:{trend_color};letter-spacing:.1em;margin-top:8px">
                       {trend_label}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── forecast bar chart ────────────────────────────────────────────
            section_header("MODEL FORECAST COMPARISON", "Predicted vs Actual — Last Test Point")
            st.plotly_chart(fig_forecast_comparison(y_test_ins, preds_ins),
                            use_container_width=True)

            # ── all-model forecast table ──────────────────────────────────────
            section_header("ALL MODEL PROJECTIONS", "Per-Model Predicted Price & Error Metrics")
            rows = []
            for mname, mpred in preds_ins.items():
                mp   = float(mpred[-1])
                mchg = ((mp - curr_price) / curr_price) * 100
                rows.append({
                    "Model":         mname,
                    "Predicted ($)": round(mp, 2),
                    "Change (%)":    round(mchg, 2),
                    "MAE ($)":       round(perf_ins[mname]["MAE"],  4),
                    "RMSE ($)":      round(perf_ins[mname]["RMSE"], 4),
                    "MAPE (%)":      round(perf_ins[mname]["MAPE"], 4),
                    "Trend":         "📈" if mp > curr_price else "📉",
                    "Best?":         "🏆" if mname == best_ins else "",
                })
            fdf = pd.DataFrame(rows).set_index("Model")

            def color_change(val):
                if isinstance(val, float):
                    return f"color: {'#00ff88' if val > 0 else '#ff3b5c' if val < 0 else '#e2e8f0'}"
                return ""

            st.dataframe(
                fdf.style
                   .applymap(color_change, subset=["Change (%)"])
                   .format({
                       "Predicted ($)": "${:.2f}",
                       "Change (%)":    "{:+.2f}%",
                       "MAE ($)":       "${:.4f}",
                       "RMSE ($)":      "${:.4f}",
                       "MAPE (%)":      "{:.4f}%",
                   }),
                use_container_width=True,
                height=min(300, 60 + len(rows) * 45),
            )

            # ── disclaimer ────────────────────────────────────────────────────
            st.markdown("""
            <div style="margin-top:24px;padding:14px 18px;
                 background:rgba(255,184,0,.04);
                 border:1px solid rgba(255,184,0,.18);border-radius:8px;
                 display:flex;align-items:flex-start;gap:12px">
              <div style="font-size:1.1rem;margin-top:2px">⚠️</div>
              <div style="font-family:Space Mono,monospace;font-size:.56rem;
                   color:#3d5273;letter-spacing:.08em;line-height:1.9">
                Forecasts are generated by ML models trained on historical market data.<br>
                They <b style="color:#ffb800">do not constitute financial advice</b>.
                Past performance is not indicative of future results.<br>
                Always conduct your own due diligence before making investment decisions.
              </div>
            </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()