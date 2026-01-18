import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

st.set_page_config(page_title="Sales Forecasting App", layout="wide")
st.title("Sales Forecasting using Time Series")
st.markdown("Forecast future sales from historical Superstore data")

uploaded_file= st.file_uploader("Upload Superstore Sales CSV", type=["csv"])
if uploaded_file:
    df= pd.read_csv(uploaded_file, encoding="latin1")
    df["Order Date"]= pd.to_datetime(df["Order Date"])
    with st.sidebar:
        st.header("Filters")
        regions= st.multiselect("Select Region", df["Region"].unique(), default=df["Region"].unique())
        categories= st.multiselect("Select Category",df["Category"].unique(), default=df["Category"].unique())
    df = df[(df["Region"].isin(regions)) &(df["Category"].isin(categories))]
        
    daily_sales = (df.groupby("Order Date", as_index=True)["Sales"].sum().sort_index())
    daily_sales = daily_sales.asfreq("D")
    daily_sales = daily_sales.ffill()
    daily_sales.index.freq = "D"
    
    st.subheader("Daily Aggregated Sales")
    st.dataframe(daily_sales.tail())
    
    st.subheader("Historical Sales Trend")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily_sales, label="Sales")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    st.pyplot(fig)
    
    forecast_days = st.slider("Select Forecast Horizon (Days)",min_value=7,max_value=90,value=30)
    
    model = ARIMA(daily_sales,order=(5, 1, 0),enforce_stationarity=False,enforce_invertibility=False)
    model_fit = model.fit()
    
    forecast_obj = model_fit.get_forecast(steps=forecast_days)
    forecast_series = forecast_obj.predicted_mean
    conf_int = forecast_obj.conf_int()
    
    forecast_df = pd.DataFrame({"Date": forecast_series.index,"Forecasted Sales": forecast_series.values})
    
    st.subheader("Forecasted Sales")
    st.dataframe(forecast_df)
    
    st.subheader("Sales Forecast Visualization")
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(daily_sales, label="Historical Sales")
    ax2.plot(forecast_series, linestyle="--", label="Forecast")

    ax2.fill_between(conf_int.index,conf_int.iloc[:, 0],conf_int.iloc[:, 1],alpha=0.2)
        
    ax2.legend()
    st.pyplot(fig2)   
    
else:
    st.info("Upload a Superstore sales CSV file to begin forecasting.")