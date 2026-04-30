# ==========================================
# CALIFORNIA HOUSING - STREAMLIT APP
# Professional ML Deployment UI
# ==========================================

import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(
    page_title="Housing Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ------------------------------
# LOAD MODEL
# ------------------------------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# ------------------------------
# LOAD DATA (for insights)
# ------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("housing.csv")

df = load_data()

# ------------------------------
# CUSTOM CSS (Professional look)
# ------------------------------
st.markdown("""
    <style>
    .main-title {
        font-size: 40px;
        font-weight: 700;
        text-align: center;
    }
    .sub-text {
        text-align: center;
        color: gray;
        margin-bottom: 30px;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------------------
# HEADER
# ------------------------------
st.markdown('<div class="main-title">🏠 Housing Price Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Gradient Boosting Model | Production ML Pipeline</div>', unsafe_allow_html=True)

# ------------------------------
# SIDEBAR INPUTS
# ------------------------------
st.sidebar.header("📥 Input Features")

longitude = st.sidebar.slider("Longitude", float(df.longitude.min()), float(df.longitude.max()), -120.0)
latitude = st.sidebar.slider("Latitude", float(df.latitude.min()), float(df.latitude.max()), 35.0)
housing_median_age = st.sidebar.slider("Housing Median Age", 1, 60, 20)
total_rooms = st.sidebar.slider("Total Rooms", 100, 10000, 2000)
total_bedrooms = st.sidebar.slider("Total Bedrooms", 50, 3000, 500)
population = st.sidebar.slider("Population", 100, 10000, 1500)
households = st.sidebar.slider("Households", 50, 5000, 800)
median_income = st.sidebar.slider("Median Income", 1.0, 15.0, 5.0)

ocean_proximity = st.sidebar.selectbox(
    "Ocean Proximity",
    df["ocean_proximity"].unique()
)

# ------------------------------
# FEATURE ENGINEERING (same as training)
# ------------------------------
rooms_per_household = total_rooms / households
bedrooms_per_room = total_bedrooms / total_rooms
population_per_household = population / households

# ------------------------------
# CREATE INPUT DATAFRAME
# ------------------------------
input_data = pd.DataFrame([{
    "longitude": longitude,
    "latitude": latitude,
    "housing_median_age": housing_median_age,
    "total_rooms": total_rooms,
    "total_bedrooms": total_bedrooms,
    "population": population,
    "households": households,
    "median_income": median_income,
    "ocean_proximity": ocean_proximity,
    "rooms_per_household": rooms_per_household,
    "bedrooms_per_room": bedrooms_per_room,
    "population_per_household": population_per_household
}])

# ------------------------------
# TABS (Professional UI)
# ------------------------------
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Data Insights", "📄 Input Summary"])

# ------------------------------
# TAB 1: PREDICTION
# ------------------------------
with tab1:
    st.subheader("Predicted House Price")

    prediction = model.predict(input_data)[0]

    st.metric(
        label="Estimated Price",
        value=f"${prediction:,.0f}"
    )

    st.info("Prediction is based on Gradient Boosting model trained on California Housing dataset.")

# ------------------------------
# TAB 2: DATA INSIGHTS
# ------------------------------
with tab2:
    st.subheader("Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.write("### Sample Data")
        st.dataframe(df.head(), use_container_width=True)

    with col2:
        st.write("### Statistics")
        st.dataframe(df.describe(), use_container_width=True)

# ------------------------------
# TAB 3: INPUT SUMMARY
# ------------------------------
with tab3:
    st.subheader("Your Input Data")
    st.dataframe(input_data, use_container_width=True)

# ------------------------------
# FOOTER
# ------------------------------
st.markdown("---")
st.caption("Built with Streamlit | ML Model: Gradient Boosting ")