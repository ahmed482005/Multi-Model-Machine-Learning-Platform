import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).parent
REG = ROOT / 'project 1 regression'
CLF = ROOT / 'project 2 classification'
IMG = ROOT / 'project 3 image classification'


@st.cache_resource
def load_regression():
    # Same best model as models.ipynb (Random Forest)
    X_train = pd.read_csv(REG / 'X_train.csv')
    y_train = pd.read_csv(REG / 'y_train.csv').squeeze()
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model, list(X_train.columns)

def regression_page():
    model, columns = load_regression()

    st.title("Seoul Bike Sharing Demand Predictor")
    st.write("Enter the conditions to predict the number of rented bikes in one hour")

    col1, col2 = st.columns(2)
    with col1:
        date = st.date_input("Date", datetime.date(2018, 6, 15))
        hour = st.slider("Hour", 0, 23, 18)
        temperature = st.number_input("Temperature (°C)", -20.0, 45.0, 20.0)
        humidity = st.slider("Humidity (%)", 0, 100, 50)
        wind = st.number_input("Wind speed (m/s)", 0.0, 10.0, 1.5)
        visibility = st.number_input("Visibility (10m)", 0, 2000, 1500)
    with col2:
        dew_point = st.number_input("Dew point temperature (°C)", -35.0, 30.0, 10.0)
        solar = st.number_input("Solar Radiation (MJ/m2)", 0.0, 4.0, 0.5)
        rainfall = st.number_input("Rainfall (mm)", 0.0, 40.0, 0.0)
        snowfall = st.number_input("Snowfall (cm)", 0.0, 10.0, 0.0)
        holiday = st.selectbox("Holiday", ['No Holiday', 'Holiday'])
        functioning = st.selectbox("Functioning Day", ['Yes', 'No'])

    if st.button("Predict"):
        # Season comes from the month, as in the dataset
        if date.month in (12, 1, 2):
            season = 'Winter'
        elif date.month in (3, 4, 5):
            season = 'Spring'
        elif date.month in (6, 7, 8):
            season = 'Summer'
        else:
            season = 'Autumn'

        values = {
            'Hour': hour,
            'Temperature(°C)': temperature,
            'Humidity(%)': humidity,
            'Wind speed (m/s)': wind,
            'Visibility (10m)': visibility,
            'Dew point temperature(°C)': dew_point,
            'Solar Radiation (MJ/m2)': solar,
            'Rainfall(mm)': rainfall,
            'Snowfall (cm)': snowfall,
            'Month': date.month,
            'Day': date.weekday(),
            'Seasons_Spring': season == 'Spring',
            'Seasons_Summer': season == 'Summer',
            'Seasons_Winter': season == 'Winter',
            'Holiday_No Holiday': holiday == 'No Holiday',
            'Functioning Day_Yes': functioning == 'Yes',
        }
        row = pd.DataFrame([values])[columns]
        prediction = model.predict(row)[0]

        st.success(f"Predicted Rented Bikes: {round(prediction)}")

@st.cache_resource
def load_classification():
    model = joblib.load(CLF / 'best_model.pkl')
    columns = list(pd.read_csv(CLF / 'X_train.csv', nrows=0).columns)
    return model, columns

def classification_page():
    model, columns = load_classification()

    st.title("Bank Term Deposit Classifier")
    st.write("Enter the client data to predict whether they will subscribe to a term deposit")

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", 18, 100, 39)
        job = st.selectbox("Job", [
            'admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired',
            'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown'])
        marital = st.selectbox("Marital status", ['married', 'single', 'divorced'])
        education = st.selectbox("Education", ['primary', 'secondary', 'tertiary', 'unknown'])
        default = st.selectbox("Has credit in default?", ['no', 'yes'])
        balance = st.number_input("Average yearly balance (euros)", -10000, 150000, 450)
        housing = st.selectbox("Has housing loan?", ['no', 'yes'])
        loan = st.selectbox("Has personal loan?", ['no', 'yes'])
    with col2:
        contact = st.selectbox("Contact type", ['cellular', 'telephone', 'unknown'])
        day = st.slider("Last contact day of month", 1, 31, 15)
        month = st.selectbox("Last contact month", [
            'jan', 'feb', 'mar', 'apr', 'may', 'jun',
            'jul', 'aug', 'sep', 'oct', 'nov', 'dec'], index=4)
        campaign = st.number_input("Contacts during this campaign", 1, 100, 2)
        pdays = st.number_input("Days since previous campaign contact (-1 = never)", -1, 1000, -1)
        previous = st.number_input("Contacts before this campaign", 0, 300, 0)
        poutcome = st.selectbox("Previous campaign outcome", ['unknown', 'failure', 'other', 'success'])

    if st.button("Predict"):
        row = dict.fromkeys(columns, 0)
        row.update(age=age, balance=balance, day=day,
                   campaign=campaign, pdays=pdays, previous=previous)

        # One-hot encoding, same as get_dummies(drop_first=True) in classification.ipynb
        categories = {
            'job': job, 'marital': marital, 'education': education, 'default': default,
            'housing': housing, 'loan': loan, 'contact': contact, 'month': month,
            'poutcome': poutcome,
        }
        for feature, value in categories.items():
            name = f"{feature}_{value}"
            if name in row:  # the dropped first category stays all zeros
                row[name] = 1

        X = pd.DataFrame([row])[columns]
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]

        if prediction == 1:
            st.success("Prediction: the client WILL subscribe (yes)")
        else:
            st.error("Prediction: the client will NOT subscribe (no)")
        st.write(f"Probability of subscribing: {probability:.1%}")

@st.cache_resource
def load_image_model():
    return joblib.load(IMG / 'best_svm_model.pkl')


def image_page():
    model = load_image_model()

    class_names = [
        'T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
    ]
    st.title("Fashion-MNIST Image Classifier")
    st.write("Upload an image to predict its clothing category")

    uploaded_file = st.file_uploader("Choose an image", type=['png', 'jpg', 'jpeg'])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('L')
        image = image.resize((28, 28))

        image = np.array(image) / 255.0
        image = image.reshape(1, 784)

        prediction = model.predict(image)

        st.image(uploaded_file, caption="Uploaded Image")
        st.success("Predicted Class: " + class_names[prediction[0]])


PAGES = {
    'Regression - Bike Demand': regression_page,
    'Classification - Bank Marketing': classification_page,
    'Image Classification - Fashion-MNIST': image_page,
}
choice = st.sidebar.radio("Choose a project", list(PAGES))
PAGES[choice]()
