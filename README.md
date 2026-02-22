# 📈 Stock Price Prediction with LSTM Model

This project demonstrates the use of deep learning models (LSTM) for predicting stock prices. It integrates data preprocessing, model training, and deployment into a user-friendly Streamlit web application.

## ✨ Features

- **📊 Data Source**: Historical stock price data retrieved using the `yfinance` Python library.
- **🎯 Target Variable**: Closing prices of stocks in the S&P 500 index.
- **🌐 Web Interface**: Interactive Streamlit app for model visualization and prediction.

## 🔄 Project Workflow

### 1. 🛠️ Data Preprocessing
- Data normalized using `MinMaxScaler`.
- Sliding window of 60 days used to create input-output sequences for LSTM.

### 2. 📘 Modeling Approaches
- **LSTM**:
  - Two LSTM layers with dense layers for output.
  - Used Adam optimizer and Mean Squared Error (MSE) loss.
  - Captures non-linear trends and long-term dependencies in stock prices.

### 3. 🚀 Deployment
- Deployed on a Streamlit web app for interactive stock selection and prediction visualization.

## 🧩 Challenges and Solutions
- **LSTM**:
  - Overfitting resolved by adding dropout layers.
  - Computationally intensive, requiring significant hardware.

## 📊 Results
- **📈 Metrics**:
  - LSTM: MAE = 2.34, MSE = 8.92, R² = 0.87.
  - LSTM excels in capturing non-linear trends and volatility.

## 🚀 How to Run

1. Clone the repository:
   
```
bash
   git clone https://github.com/your_username/your_project.git
   cd your_project
   
```
2. Install dependencies:
   
```
bash
   pip install -r requirements.txt
   
```
3. Run the Streamlit app:
   
```
bash
   streamlit run stock_app.py
   
```

## 🌟 Future Directions
- Incorporate external factors like macroeconomic indicators and sentiment analysis.
- Explore advanced models (e.g., Transformers) for improved predictions.
- Add more features like technical indicators.

## 🌐 Live Demo
Check out the deployed web app: [Stock Price Predictor](https://stockpredictsp500.streamlit.app/)
