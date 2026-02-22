import streamlit as st 
from datetime import date
import yfinance as yf
import lstm  # Import LSTM module
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

START = "2015-01-01"
TODAY = date.today().strftime("%Y-%m-%d")

st.set_page_config(
    page_title="Stock Trends Analysis",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Title and Tagline Styling
st.markdown(
    """
    <style>
    .stApp {
    background: #f3e8ff;
    }
    .title-container {
        text-align: center;
        margin-top: -50px;
    }
    .title-container h1 {
        font-family: 'Trebuchet MS', sans-serif;
        font-size: 36px;
        margin-bottom: 10px;
    }
    .title-container p {
        font-size: 18px;
        font-style: italic;
        margin-top: -10px;
        color: #333333;
    }
    </style>

    <div class='title-container'>
        <h1>📈 LSTM-Driven Real-Time Time Series Analysis for Live Stock Trends</h1>
        <p>"Unlock Insights, Spot Trends, Stay Ahead"</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Sidebar: Stock & Section Selection
st.sidebar.header("Select Stock")
stock_mapping = {
    "AbbVie": "ABBV",
    "Accenture": "ACN",
    "Adobe": "ADBE",
    "Advanced Micro Devices": "AMD",
    "Alphabet Class A": "GOOGL",
    "Alphabet Class C": "GOOG",
    "Amazon": "AMZN",
    "Apple": "AAPL",
    "Bank of America": "BAC",
    "Berkshire Hathaway": "BRK.B",
    "Broadcom": "AVGO",
    "Chevron": "CVX",
    "Cisco Systems": "CSCO",
    "Citigroup": "C",
    "Coca-Cola": "KO",
    "Comcast": "CMCSA",
    "Costco": "COST",
    "Exxon Mobil": "XOM",
    "Home Depot": "HD",
    "Intel": "INTC",
    "JPMorgan Chase": "JPM",
    "Johnson & Johnson": "JNJ",
    "Mastercard": "MA",
    "McDonald's": "MCD",
    "Meta Platforms": "META",
    "Microsoft": "MSFT",
    "Nike": "NKE",
    "NVIDIA": "NVDA",
    "PepsiCo": "PEP",
    "Pfizer": "PFE",
    "Procter & Gamble": "PG",
    "Salesforce": "CRM",
    "Tesla": "TSLA",
    "Texas Instruments": "TXN",
    "The Boeing Company": "BA",
    "The Charles Schwab Corporation": "SCHW",
    "The Goldman Sachs Group": "GS",
    "The Home Depot": "HD",
    "The Procter & Gamble Company": "PG",
    "The Walt Disney Company": "DIS",
    "Thermo Fisher Scientific": "TMO",
    "UnitedHealth Group": "UNH",
    "Verizon": "VZ",
    "Visa": "V",
    "Walmart": "WMT",
    "Wells Fargo": "WFC",
    "Walt Disney": "DIS",
}

company_name = st.sidebar.selectbox("Company", [""] + list(stock_mapping.keys()))

section = st.sidebar.radio(
    "Navigate to Section",
    options=["Overview", "Predictions", "Dividends", "Financials", "Balance Sheet", "Cash Flow"]
)

if company_name:
    ticker = stock_mapping[company_name]
    st.sidebar.success(f"Selected: {company_name} ({ticker})")

    @st.cache_data
    def load_data(ticker):
        data = yf.download(ticker, START, TODAY)
        data.reset_index(inplace=True)
        return data

    data = load_data(ticker)
    ticker_obj = yf.Ticker(ticker)

    if section == "Overview":
        csv = data.to_csv(index=False).encode('utf-8')
        st.sidebar.download_button(
            label="📥 Download Stock Data as CSV",
            data=csv,
            file_name=f"{ticker}_stock_data.csv",
            mime='text/csv'
        )

        st.success("📈 Stock Data Loaded Successfully!")

        st.subheader(f"📊 Time Series Analysis & Stock Insights for {company_name}")
        st.write(f"Date Range: {START} to {TODAY}")
        st.write(f"Total Data Points: {data.shape[0]}")

        # Calculate key statistics
        mean_price = data["Close"].mean()
        max_price = data["Close"].max()
        min_price = data["Close"].min()
        st.write(
            f"""
            - **Average Closing Price**: ${float(mean_price):.2f}
            - **Highest Closing Price**: ${float(max_price):.2f}
            - **Lowest Closing Price**: ${float(min_price):.2f}
            """
        )
        
        # Display historical trends
        st.write("### Historical Data Visualization")
        st.line_chart(data.set_index("Date")["Close"])

        # Volatility (Standard Deviation)
        volatility = data["Close"].std()
        st.write(f"- **Price Volatility (Standard Deviation)**: ${float(volatility):.2f}")

        # Moving Averages
        ma100 = data['Close'].rolling(100).mean()
        ma200 = data['Close'].rolling(200).mean()
        
        # Chart 1: Closing Price vs Time
        st.subheader("Closing Price vs Time")
        st.line_chart(data.set_index("Date")["Close"])

        # Chart 2: Closing Price vs Time with 100MA
        ma_df = data.copy()
        ma_df["100_Days_MA"] = ma100
        ma_df = ma_df[["Date", "Close", "100_Days_MA"]]
        ma_df.columns = ["Date", "Close", "100_Days_MA"]

        st.subheader("Closing Price vs Time with 100 Days Moving Average")
        st.line_chart(ma_df.set_index("Date"))

        # Chart 3: Closing Price vs Time with 100MA and 200MA
        data['Date'] = pd.to_datetime(data['Date'])
        data.columns = [col if not isinstance(col, tuple) else col[0] for col in data.columns]
        data['100_Days_MA'] = data['Close'].rolling(100).mean()
        data['200_Days_MA'] = data['Close'].rolling(200).mean()

        ma_df = data[['Date', 'Close', '100_Days_MA', '200_Days_MA']].copy()
        ma_df.set_index('Date', inplace=True)

        st.subheader("📈 Closing Price with 100 & 200 Days Moving Averages")
        st.line_chart(ma_df)

    elif section == "Predictions":
        st.subheader(f"📈 LSTM's Forecast Evaluation for {company_name}")
        
        with st.spinner("Building and training LSTM model..."):
            x_train, y_train, scaler = lstm.preprocess_data(data)
            model = lstm.build_lstm_model(x_train.shape)
            model = lstm.train_lstm_model(model, x_train, y_train)
        
        st.success("Model training complete!")

        # Predictions
        predictions = lstm.make_predictions(model, data, scaler)
        prediction_days = len(data["Close"]) - len(predictions)
        predicted_dates = data["Date"].iloc[prediction_days:].reset_index(drop=True)

        # Calculate confidence intervals (±5% of predictions)
        confidence_margin = 0.05  # 5% margin
        upper_bound = predictions * (1 + confidence_margin)
        lower_bound = predictions * (1 - confidence_margin)

        # Update the prediction DataFrame
        predicted_df = pd.DataFrame({
            "Date": predicted_dates,
            "Predicted Close": predictions.flatten(),
            "Upper Bound": upper_bound.flatten(),
            "Lower Bound": lower_bound.flatten()
        })

        # Display Performance Metrics
        true_values = data["Close"].iloc[-len(predictions):].values
        mae = np.mean(np.abs(predictions.flatten() - true_values))
        mse = np.mean((predictions.flatten() - true_values) ** 2)
        rmse = np.sqrt(mse)

        st.write(
            f"""
            - **Mean Absolute Error (MAE)**: ${mae:.2f}
            - **Mean Squared Error (MSE)**: ${mse:.2f}
            - **Root Mean Squared Error (RMSE)**: ${rmse:.2f}
            """
        )
        

        # Plot predictions with confidence intervals
        st.subheader("Predicted Close Prices with Confidence Intervals")
        fig, ax = plt.subplots(figsize=(10, 6))

        # Plot predicted close prices
        ax.plot(predicted_df["Date"], predicted_df["Predicted Close"], label="Predicted", color="blue")
        # Plot confidence intervals
        ax.fill_between(
            predicted_df["Date"],
            predicted_df["Lower Bound"],
            predicted_df["Upper Bound"],
            color="blue",
            alpha=0.2,
            label="Confidence Interval (±5%)"
        )

        # Customize plot
        ax.set_title(f"Predicted Close Prices for {company_name} with Confidence Intervals", fontsize=16)
        ax.set_xlabel("Date", fontsize=12)
        ax.set_ylabel("Close Price (USD)", fontsize=12)
        ax.legend(loc="upper left")
        plt.xticks(rotation=45)

        # Streamlit display
        st.pyplot(fig)

        # Interactive chart
        interactive_pred_df = predicted_df[["Date", "Predicted Close", "Lower Bound", "Upper Bound"]].copy()
        interactive_pred_df = interactive_pred_df.set_index("Date")
        st.subheader("Predicted Close Prices (Interactive)")
        st.line_chart(interactive_pred_df)

    elif section == "Dividends":
        st.subheader(f"💰 Dividends for {company_name}")
        dividends = ticker_obj.dividends
        if not dividends.empty:
            st.line_chart(dividends)
            st.dataframe(dividends.reset_index().rename(columns={"Date": "Date", "Dividends": "Dividend Value"}))
        else:
            st.info("No dividend data available.")

    elif section == "Financials":
        st.subheader(f"📊 Financials for {company_name}")
        st.dataframe(ticker_obj.financials)

    elif section == "Balance Sheet":
        st.subheader(f"📋 Balance Sheet for {company_name}")
        st.dataframe(ticker_obj.balance_sheet)

    elif section == "Cash Flow":
        st.subheader(f"💸 Cash Flow Statement for {company_name}")
        st.dataframe(ticker_obj.cashflow)

else:
    st.info("Please select a company from the sidebar to get started.")
