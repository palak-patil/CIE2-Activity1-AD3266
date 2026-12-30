import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ["T1", "RH_1", "T2", "RH_2", "T_out"]
LABELS = {"T1": "Kitchen temperature (°C)", "RH_1": "Kitchen humidity (%)",
          "T2": "Living room temperature (°C)", "RH_2": "Living room humidity (%)",
          "T_out": "Outdoor temperature (°C)"}

st.set_page_config(page_title="Appliance Energy Predictor", layout="wide")


@st.cache_resource
def train():
    data = pd.read_csv("energy_data.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data["Appliances"], test_size=0.20, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    return data, model, y_test, model.predict(X_test)


data, model, y_test, y_pred = train()

st.title("Household Appliance Energy Predictor")
st.write("Multiple Linear Regression on the UCI Appliances Energy Prediction dataset.")

st.subheader("Enter readings")
cols = st.columns(len(FEATURES))
values = {}
for col, f in zip(cols, FEATURES):
    values[f] = col.number_input(
        LABELS[f], min_value=float(data[f].min()), max_value=float(data[f].max()),
        value=float(data[f].median()), step=0.1)

pred = model.predict(pd.DataFrame([values]))[0]
st.metric("Predicted appliance energy per 10 minutes", f"{max(pred, 0):.1f} Wh")
if pred < 0:
    st.info("The linear model gave a negative value for these inputs, so 0 is shown.")

st.subheader("Model performance on test data")
a, b, c = st.columns(3)
a.metric("MAE", f"{mean_absolute_error(y_test, y_pred):.2f} Wh")
b.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, y_pred)):.2f} Wh")
c.metric("R²", f"{r2_score(y_test, y_pred):.4f}")
st.caption("R² is low: these five readings explain only a small part of energy use.")

left, right = st.columns(2)
with left:
    st.subheader("Actual vs predicted")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(y_test, y_pred, alpha=0.3, s=12)
    hi = max(y_test.max(), y_pred.max())
    ax.plot([0, hi], [0, hi], "r--")
    ax.set_xlabel("Actual (Wh)")
    ax.set_ylabel("Predicted (Wh)")
    st.pyplot(fig)
with right:
    st.subheader("Regression coefficients")
    st.table(pd.DataFrame({"Term": ["Intercept"] + FEATURES,
                           "Value": [model.intercept_] + list(model.coef_)}))
