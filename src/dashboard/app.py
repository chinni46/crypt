import os
import logging
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from src.database.database_manager import DatabaseManager
from src.database.models import Asset, NewsArticle, NewsAssetMention
from src.preprocessing.data_processor import DataProcessor
from src.eda.exploratory_analysis import CryptoAnalyzer
from src.models.model_factory import ModelFactory
from src.sentiment.sentiment_analyzer import SentimentAnalyzer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_price_data(db: DatabaseManager, asset_symbol: str, days: int = 90) -> pd.DataFrame:
    end = datetime.utcnow()
    start = end - timedelta(days=days)
    session = db.get_session()
    try:
        from src.database.models import Asset, Price

        asset = session.query(Asset).filter(Asset.symbol == asset_symbol).first()
        if asset is None:
            return pd.DataFrame()

        q = (
            session.query(Price)
            .filter(Price.asset_id == asset.id)
            .filter(Price.timestamp >= start)
            .filter(Price.timestamp <= end)
            .order_by(Price.timestamp.asc())
        )

        rows = q.all()
        if not rows:
            return pd.DataFrame()

        data = [
            {
                "timestamp": r.timestamp,
                "open": r.open,
                "high": r.high,
                "low": r.low,
                "close": r.close,
                "volume": r.volume,
            }
            for r in rows
        ]
        df = pd.DataFrame(data).set_index("timestamp").sort_index()
        return df
    finally:
        session.close()


def load_sentiment_series(
    db: DatabaseManager,
    asset_symbol: str,
    days: int = 90,
    freq: str = "1D",
) -> pd.DataFrame:
    """Load aggregated sentiment for an asset over a window.

    Returns a DataFrame indexed by time with columns like 'sentiment_mean' and 'sentiment_count'.
    """
    session = db.get_session()
    try:
        asset = session.query(Asset).filter(Asset.symbol == asset_symbol).first()
        if asset is None:
            return pd.DataFrame()

        end = datetime.utcnow()
        start = end - timedelta(days=days)

        q = (
            session.query(NewsArticle.published_at, NewsAssetMention.sentiment_score)
            .join(NewsAssetMention, NewsAssetMention.article_id == NewsArticle.id)
            .filter(NewsAssetMention.asset_id == asset.id)
            .filter(NewsArticle.published_at != None)  # noqa: E711
            .filter(NewsArticle.published_at >= start)
            .filter(NewsArticle.published_at <= end)
        )
        rows = q.all()
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(
            {"timestamp": [r[0] for r in rows], "sentiment_score": [r[1] for r in rows]}
        )
        df = df.set_index("timestamp").sort_index()

        # Resample and aggregate
        agg = df.resample(freq).agg(["mean", "count"])
        agg.columns = ["_".join(col).strip("_") for col in agg.columns.values]
        return agg
    finally:
        session.close()


def main() -> None:
    st.set_page_config(page_title="Crypto Analysis System", layout="wide")
    st.title("📈 Cryptocurrency Analysis & Forecasting")

    db_url = os.getenv("DATABASE_URL", "sqlite:///crypto_analysis.db")
    db = DatabaseManager(db_url)

    # Sidebar controls
    with st.sidebar:
        st.header("Configuration")
        asset_symbol = st.text_input("Asset symbol", value="BTC")
        lookback_days = st.slider("Lookback window (days)", 7, 365, 90)
        model_type = st.selectbox("Forecast model", ["arima", "prophet", "lstm"])
        forecast_horizon = st.slider("Forecast horizon (days)", 1, 30, 7)
        use_sentiment_feature = st.checkbox("Use sentiment as feature (ARIMA only)", value=False)

    # Load data
    df = load_price_data(db, asset_symbol, days=lookback_days)
    if df.empty:
        st.warning("No price data found in the database for this asset/time range.")
        st.stop()

    # Preprocess
    processor = DataProcessor(df)
    df_proc = (
        processor
        .resample_data("1D")
        .add_returns()
        .handle_missing(method="ffill_bfill")
        .get_data()
    )

    # Load aggregated sentiment once for this asset/time window (used later)
    sentiment_agg = load_sentiment_series(db, asset_symbol, days=lookback_days, freq="1D")

    # EDA section
    st.subheader("Price & Volume")
    analyzer = CryptoAnalyzer(df_proc)
    col1, col2 = st.columns(2)
    with col1:
        fig_price = analyzer.plot_price_series(title=f"{asset_symbol} Price")
        st.pyplot(fig_price)
    with col2:
        fig_vol = analyzer.plot_volume(title=f"{asset_symbol} Volume")
        st.pyplot(fig_vol)

    # Forecasting section
    st.subheader("Forecasting")
    close_series = df_proc["close"].dropna()
    if close_series.empty:
        st.info("Not enough data for forecasting.")
    else:
        # Single selected model forecast
        model = ModelFactory.create_model(model_type)
        if model_type in ("arima", "prophet"):
            # Fit on closing prices (optionally with sentiment for ARIMA)
            if model_type == "prophet":
                train_df = pd.DataFrame({"ds": close_series.index, "y": close_series.values})
                model.fit(train_df)
                future_dates = pd.date_range(
                    close_series.index[-1] + timedelta(days=1),
                    periods=forecast_horizon,
                    freq="D",
                )
                y_pred = model.predict(future_dates)
                forecast_index = future_dates
            else:
                # ARIMA, optionally with sentiment exogenous feature
                if use_sentiment_feature and not sentiment_agg.empty:
                    sent_aligned = sentiment_agg.reindex(df_proc.index, method="ffill")
                    exog_series = sent_aligned["sentiment_score_mean"].reindex(close_series.index, method="ffill").fillna(0.0)
                    exog_train = pd.DataFrame({"sentiment": exog_series.values}, index=close_series.index)

                    from src.models.arima_model import ARIMAModel

                    arima_model = ARIMAModel(auto=True)
                    arima_model.fit(exog_train, close_series)

                    # For future exogenous values, hold last sentiment constant
                    last_sent = float(exog_series.iloc[-1]) if not exog_series.empty else 0.0
                    future_dates = pd.date_range(
                        close_series.index[-1] + timedelta(days=1),
                        periods=forecast_horizon,
                        freq="D",
                    )
                    future_exog = pd.DataFrame(
                        {"sentiment": [last_sent] * forecast_horizon}, index=future_dates
                    )
                    y_pred = arima_model.predict(future_exog)
                    forecast_index = future_dates
                else:
                    model.fit(close_series)
                    y_pred = model.predict(forecast_horizon)
                    forecast_index = pd.date_range(
                        close_series.index[-1] + timedelta(days=1),
                        periods=forecast_horizon,
                        freq="D",
                    )
        else:
            # Simple LSTM on close price only
            import numpy as np

            X = close_series.values.reshape(-1, 1)
            model.fit(X)
            y_pred = model.predict(steps=forecast_horizon).flatten()
            forecast_index = pd.date_range(
                close_series.index[-1] + timedelta(days=1),
                periods=forecast_horizon,
                freq="D",
            )

        forecast_df = pd.DataFrame(
            {"close": list(close_series.values) + list(y_pred)},
            index=list(close_series.index) + list(forecast_index),
        )
        st.line_chart(forecast_df)

        # Model comparison: ARIMA vs Prophet vs LSTM
        st.subheader("Model Comparison")
        from src.models.arima_model import ARIMAModel
        from src.models.prophet_model import ProphetModel
        from src.models.lstm_model import LSTMModel

        horizon = forecast_horizon
        history = close_series

        results = {}
        forecasts = {}

        # Train/test split (simple: last horizon points for test)
        if len(history) > 2 * horizon:
            split_idx = -horizon
            train_series = history.iloc[:split_idx]
            test_series = history.iloc[split_idx:]
        else:
            train_series = history
            test_series = pd.Series([], dtype=float)

        # ARIMA
        try:
            arima = ARIMAModel(auto=True)
            arima.fit(train_series)
            arima_forecast = arima.predict(horizon)
            forecasts["ARIMA"] = arima_forecast
            if not test_series.empty:
                from sklearn.metrics import mean_squared_error, mean_absolute_error
                import numpy as np

                y_true = test_series.values
                y_pred = arima_forecast[: len(y_true)]
                mse = float(mean_squared_error(y_true, y_pred))
                rmse = float(np.sqrt(mse))
                mae = float(mean_absolute_error(y_true, y_pred))
                results["ARIMA"] = {"RMSE": rmse, "MAE": mae}
        except Exception as exc:
            logger.error("ARIMA comparison failed: %s", exc)

        # Prophet
        try:
            prophet = ProphetModel()
            train_df = pd.DataFrame({"ds": train_series.index, "y": train_series.values})
            prophet.fit(train_df)
            future_dates = pd.date_range(
                history.index[-1] + timedelta(days=1),
                periods=horizon,
                freq="D",
            )
            prophet_forecast = prophet.predict(future_dates)
            forecasts["Prophet"] = prophet_forecast
            if not test_series.empty:
                from sklearn.metrics import mean_squared_error, mean_absolute_error
                import numpy as np

                y_true = test_series.values
                y_pred = prophet_forecast[: len(y_true)]
                mse = float(mean_squared_error(y_true, y_pred))
                rmse = float(np.sqrt(mse))
                mae = float(mean_absolute_error(y_true, y_pred))
                results["Prophet"] = {"RMSE": rmse, "MAE": mae}
        except Exception as exc:
            logger.error("Prophet comparison failed: %s", exc)

        # LSTM (simple univariate)
        try:
            import numpy as np

            lstm = LSTMModel(sequence_length=min(30, max(5, len(train_series) // 5)))
            X_train = train_series.values.reshape(-1, 1)
            lstm.fit(X_train, epochs=30, verbose=0)
            lstm_forecast = lstm.predict(steps=horizon).flatten()
            forecasts["LSTM"] = lstm_forecast
            if not test_series.empty:
                from sklearn.metrics import mean_squared_error, mean_absolute_error
                import numpy as np

                y_true = test_series.values
                y_pred = lstm_forecast[: len(y_true)]
                mse = float(mean_squared_error(y_true, y_pred))
                rmse = float(np.sqrt(mse))
                mae = float(mean_absolute_error(y_true, y_pred))
                results["LSTM"] = {"RMSE": rmse, "MAE": mae}
        except Exception as exc:
            logger.error("LSTM comparison failed: %s", exc)

        # Show metrics table
        if results:
            metrics_df = pd.DataFrame(results).T
            st.dataframe(metrics_df)

        # Combined forecast chart
        if forecasts:
            compare_index = pd.date_range(
                history.index[-1] + timedelta(days=1),
                periods=horizon,
                freq="D",
            )
            compare_df = pd.DataFrame(index=compare_index)
            for name, fc in forecasts.items():
                compare_df[name] = fc[: len(compare_index)]
            st.line_chart(compare_df)

    # Sentiment vs price section
    st.subheader("Sentiment vs Price")
    if sentiment_agg.empty:
        st.info("No sentiment data found for this asset. Ingest news first using the CryptoPanic pipeline.")
    else:
        # Align price and sentiment
        combined = pd.DataFrame(index=df_proc.index)
        combined["close"] = df_proc["close"]
        # upsample sentiment to price index by forward-fill
        sent_aligned = sentiment_agg.reindex(df_proc.index, method="ffill")
        combined["sentiment_mean"] = sent_aligned["sentiment_score_mean"]

        st.line_chart(combined[["close", "sentiment_mean"]])

    # Manual sentiment analysis demo
    st.subheader("Manual Sentiment Analysis")
    user_text = st.text_area("Enter news / tweet text to analyze", key="manual_sentiment")
    if user_text.strip():
        analyzer_sent = SentimentAnalyzer()
        res = analyzer_sent.analyze_text(user_text.strip())
        st.json(res)


if __name__ == "__main__":
    main()
