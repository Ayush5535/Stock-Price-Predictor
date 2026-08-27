import os
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from keras.models import Sequential, load_model
from keras.layers import LSTM, Dense, Dropout, BatchNormalization
from keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

# --- CONFIGURATIONS ---
st.set_page_config(page_title="Stock Market Predictor", layout="wide")
st.title("🔮 Stock Price Predictor")

# --- SIDEBAR ---
st.sidebar.header("Configuration")
symbol = st.sidebar.text_input("Stock Symbol", "AAPL", help="e.g., GOOG, AAPL, MSFT, TSLA or any valid stock ticker").upper()
start = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))
end = st.sidebar.date_input("End Date", pd.to_datetime("today"))
pred_days = st.sidebar.slider("Days to Predict", 1, 20, 7)
SEQ_LEN = st.sidebar.slider("Sequence Length (lookback)", 30, 120, 60)
retrain = st.sidebar.checkbox("Retrain Model", False)
st.sidebar.markdown("---")

MODEL_DIR = "models"
MODEL_NAME = f"{symbol}_lstm_{SEQ_LEN}.keras"
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

# --- FETCH & PROCESS DATA ---
@st.cache_data(show_spinner=False)
def load_data(symbol, start, end):
    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty or "Close" not in df.columns:
        return None
    # Features
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["MA200"] = df["Close"].rolling(200).mean()
    df["Returns"] = df["Close"].pct_change()
    df = df.dropna()
    return df

data = load_data(symbol, start, end)
if data is None or len(data) < SEQ_LEN + pred_days + 1:
    st.error("No data found or insufficient data for selected period/sequence length.")
    st.stop()

FEATURES = ["Close", "MA20", "MA50", "MA200", "Volume", "Returns"]
data_ml = data[FEATURES]

# --- SCALING & SEQUENCE CREATION ---
scalers = {}
for col in FEATURES:
    scaler = MinMaxScaler()
    data_ml[col] = scaler.fit_transform(data_ml[[col]])
    scalers[col] = scaler

# Function to build sequences for supervised learning
def make_sequences(df, seq_len=SEQ_LEN, target_col="Close"):
    X, y = [], []
    arr = df.values
    for i in range(seq_len, len(arr)):
        X.append(arr[i-seq_len:i])
        y.append(arr[i, df.columns.get_loc(target_col)])
    return np.array(X), np.array(y)

# TRAIN/TEST SPLIT (80/20)
split = int(0.8 * len(data_ml))
train_df, test_df = data_ml.iloc[:split], data_ml.iloc[split:]
X_train, y_train = make_sequences(train_df, SEQ_LEN)
X_test, y_test = make_sequences(test_df, SEQ_LEN)

# --- BUILD LSTM MODEL ---
def build_model(input_shape):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.25),
        LSTM(64),
        BatchNormalization(),
        Dense(32, activation='relu'),
        Dropout(0.25),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)

# --- TRAIN/LOAD MODEL ---
if os.path.exists(MODEL_PATH) and not retrain:
    model = load_model(MODEL_PATH)
else:
    with st.spinner("Training LSTM model. Please wait..."):
        model = build_model((SEQ_LEN, len(FEATURES)))
        model.fit(X_train, y_train,
                  epochs=40,
                  batch_size=32,
                  validation_data=(X_test, y_test),
                  callbacks=[early_stop],
                  verbose=0)
        model.save(MODEL_PATH)
    st.success("Model training complete!")

# --- INVERSE TRANSFORMATION ---
def inverse_close(arr):
    return scalers["Close"].inverse_transform(arr.reshape(-1,1)).flatten()

# ---- EVALUATE PERFORMANCE ----
preds_scaled = model.predict(X_test, verbose=0).flatten()
y_test_real = inverse_close(y_test)
preds_real = inverse_close(preds_scaled)
rmse = np.sqrt(mean_squared_error(y_test_real, preds_real))
mae = mean_absolute_error(y_test_real, preds_real)
mape = np.mean(np.abs((y_test_real - preds_real) / (y_test_real + 1e-10))) * 100
accuracy = 100 - mape

# --- DISPLAY PERFORMANCE METRICS ---
st.markdown(f"#### Model Performance (Test Set):")
col1, col2, col3, col4 = st.columns(4)
col1.metric("RMSE", f"${rmse:.2f}")
col2.metric("MAE", f"${mae:.2f}")
col3.metric("MAPE", f"{mape:.2f}%")
col4.metric("Accuracy", f"{accuracy:.2f}%")

# --- VISUAL COMPARISON ---
st.markdown("#### Predicted vs Actual Closing Price")
fig = go.Figure()
fig.add_trace(go.Scatter(y=y_test_real, name='Actual', line=dict(color='green')))
fig.add_trace(go.Scatter(y=preds_real, name='Predicted', line=dict(color='red', dash='dot')))
fig.update_layout(hovermode='x', height=400, legend=dict(x=0.5, y=1.15, xanchor='center', orientation='h'))
st.plotly_chart(fig, use_container_width=True)

# --- FUTURE FORECAST ---
st.markdown(f"#### {pred_days}-Day Future Price Forecast")
try:
    last_seq = data_ml.values[-SEQ_LEN:].copy()
    fut_preds_scaled = []
    for _ in range(pred_days):
        inp = last_seq[-SEQ_LEN:].reshape(1, SEQ_LEN, len(FEATURES))
        pred = model.predict(inp, verbose=0)[0, 0]
        new_row = last_seq[-1].copy()
        new_row[0] = pred  # update Close only
        last_seq = np.vstack([last_seq, new_row])
        fut_preds_scaled.append(pred)
    fut_prices = inverse_close(np.array(fut_preds_scaled))
    fut_dates = pd.date_range(data.index[-1] + pd.Timedelta(days=1), periods=pred_days)
    forecast_df = pd.DataFrame({'Date': fut_dates, 'Forecast_Price': fut_prices})
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=data.index[-50:], y=inverse_close(data_ml['Close'].values[-50:]), name="Recent Actual"))
    fig2.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Forecast_Price'], name='Forecast', line=dict(color='red')))
    st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(forecast_df)
except Exception as e:
    st.error(f"Forecast Error: {e}")

# --- OPTION: DOWNLOAD FORECAST ---
csv = forecast_df.to_csv(index=False).encode('utf-8')
st.download_button("Download Forecast (CSV)", csv, "future_forecast.csv", "text/csv")
