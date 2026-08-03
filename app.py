# -*- coding: utf-8 -*-
"""
Customer Churn Prediction App
------------------------------
Streamlit app that loads a trained GaussianNB churn model (churn_model.pkl),
its StandardScaler (scaler.pkl), and the expected feature order
(feature_names.pkl) to predict whether a telecom customer will churn.

IMPORTANT NOTE ON ENCODING
--------------------------
The uploaded training script (class23_model_saving_.py) loads an already
fully-numeric, pre-scaled training set (X_train_scaled.csv) -- the actual
label-encoding step that turns text categories (e.g. "Month-to-month",
"Fiber optic") into numbers isn't included in what was provided.

To let this app accept human-friendly raw inputs, the ENCODING_MAPS below
assume standard alphabetical label-encoding (the common convention used in
these course notebooks, e.g. sklearn's LabelEncoder applied column-by-column).
This was cross-checked against the scaler's stored means where possible
(e.g. SeniorCitizenCategory's mean matches SeniorCitizen's mean exactly,
confirming Non-Senior=0 / Senior=1).

If your real training pipeline encoded categories differently, edit the
ENCODING_MAPS dictionary below to match -- everything else in the app will
keep working.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

# ----------------------------------------------------------------------
# Load artifacts (cached so they only load once)
# ----------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_names = list(joblib.load("feature_names.pkl"))
    metadata = joblib.load("metadata.pkl")
    return model, scaler, feature_names, metadata


model, scaler, FEATURE_NAMES, metadata = load_artifacts()

# ----------------------------------------------------------------------
# Encoding maps (alphabetical label-encoding assumption -- see note above)
# ----------------------------------------------------------------------
ENCODING_MAPS = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "MultipleLines": {"No": 0, "No phone service": 1, "Yes": 2},
    "InternetService": {"DSL": 0, "Fiber optic": 1, "No": 2},
    "OnlineSecurity": {"No": 0, "No internet service": 1, "Yes": 2},
    "OnlineBackup": {"No": 0, "No internet service": 1, "Yes": 2},
    "DeviceProtection": {"No": 0, "No internet service": 1, "Yes": 2},
    "TechSupport": {"No": 0, "No internet service": 1, "Yes": 2},
    "StreamingTV": {"No": 0, "No internet service": 1, "Yes": 2},
    "StreamingMovies": {"No": 0, "No internet service": 1, "Yes": 2},
    "Contract": {"Month-to-month": 0, "One year": 1, "Two year": 2},
    "PaperlessBilling": {"No": 0, "Yes": 1},
    "PaymentMethod": {
        "Bank transfer (automatic)": 0,
        "Credit card (automatic)": 1,
        "Electronic check": 2,
        "Mailed check": 3,
    },
    "TenureGroup": {"0-1 Year": 0, "1-2 Year": 1, "2-4 Year": 2, "4-6 Year": 3},
    "MonthlyChargesCategory": {"High": 0, "Low": 1, "Medium": 2},
    "TotalChargesCategory": {"High": 0, "Low": 1, "Medium": 2},
    "SeniorCitizenCategory": {"Non-Senior": 0, "Senior": 1},
}

# Median MonthlyCharges from the training set (used for the HighMonthlyCharges flag).
# The standard Telco Customer Churn dataset's median is ~70.35 -- update this if your
# actual training data median differs.
MEDIAN_MONTHLY_CHARGES = 70.35

SERVICE_COLUMNS = [
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies",
]


def tenure_group(tenure):
    if tenure <= 12:
        return "0-1 Year"
    elif tenure <= 24:
        return "1-2 Year"
    elif tenure <= 48:
        return "2-4 Year"
    else:
        return "4-6 Year"


def monthly_charge_category(charge):
    if charge <= 35:
        return "Low"
    elif charge <= 70:
        return "Medium"
    else:
        return "High"


def total_charge_category(total):
    if total <= 1000:
        return "Low"
    elif total <= 3000:
        return "Medium"
    else:
        return "High"


def build_feature_row(raw):
    """Recreate every engineered feature from class9_feature_engineering.py,
    encode categoricals, and return a single-row DataFrame in FEATURE_NAMES order."""

    row = dict(raw)  # copy of raw inputs

    # --- Engineered features (mirrors class9_feature_engineering.py) ---
    row["TenureGroup"] = tenure_group(raw["tenure"])
    row["MonthlyChargesCategory"] = monthly_charge_category(raw["MonthlyCharges"])
    row["TotalChargesCategory"] = total_charge_category(raw["TotalCharges"])
    row["AverageMonthlySpend"] = raw["TotalCharges"] / (raw["tenure"] + 1)
    row["EngagementScore"] = raw["tenure"] + raw["MonthlyCharges"]
    row["ServiceCount"] = sum(1 for c in SERVICE_COLUMNS if raw[c] != "No")
    row["LongTermCustomer"] = 1 if raw["tenure"] >= 24 else 0
    # NOTE: class9 computed this against the *training set's* median MonthlyCharges.
    # We don't have that training set here, so we use the typical Telco Churn dataset
    # median (~70.35) as a stand-in. Adjust MEDIAN_MONTHLY_CHARGES below if you know
    # the exact value used when the model was trained.
    row["HighMonthlyCharges"] = 1 if raw["MonthlyCharges"] > MEDIAN_MONTHLY_CHARGES else 0
    row["PaperlessBillingFlag"] = 1 if raw["PaperlessBilling"] == "Yes" else 0
    row["SeniorCitizenCategory"] = "Senior" if raw["SeniorCitizen"] == 1 else "Non-Senior"

    # --- Encode categoricals to numbers ---
    encoded = {}
    for col in FEATURE_NAMES:
        val = row[col]
        if col in ENCODING_MAPS:
            encoded[col] = ENCODING_MAPS[col].get(val, 0)
        else:
            encoded[col] = val

    df_row = pd.DataFrame([encoded], columns=FEATURE_NAMES)
    return df_row


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.title("📉 Customer Churn Predictor")
st.caption(
    f"Model: **{metadata.get('Model', 'N/A')}** · Target: **{metadata.get('Target', 'N/A')}** "
    f"· Version: **{metadata.get('Version', 'N/A')}**"
)
st.write("Fill in the customer's details below to predict whether they are likely to churn.")

# ----------------------------------------------------------------------
# EDA-derived insights (from class3_&4_eda.py) — shown as reference context
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("📊 Key Churn Drivers")
    st.caption("From exploratory data analysis on the training data")
    st.markdown(
        """
- **Contract type**: Month-to-month customers churn far more than 1- or 2-year contract customers
- **Tenure**: Shorter-tenure customers churn more frequently
- **Monthly charges**: Higher monthly charges are associated with higher churn
- **Internet service**: Fiber optic users show higher churn rates than DSL or no-internet customers
- **Payment method**: Electronic check payers tend to churn more than other payment methods
        """
    )
    st.divider()
    st.caption(
        "These patterns come from the project's EDA notebook and are shown for context — "
        "the prediction above still comes from the trained model, not these rules of thumb."
    )

with st.form("churn_form"):
    st.subheader("Demographics")
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
    with col2:
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    with col3:
        partner = st.selectbox("Has Partner", ["No", "Yes"])
    dependents = st.selectbox("Has Dependents", ["No", "Yes"])

    st.subheader("Account Info")
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
    with col2:
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=65.0, step=1.0)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=800.0, step=10.0)

    st.subheader("Services")
    col1, col2 = st.columns(2)
    with col1:
        phone_service = st.selectbox("Phone Service", ["No", "Yes"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    with col2:
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    raw = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    try:
        feature_row = build_feature_row(raw)
        scaled = pd.DataFrame(scaler.transform(feature_row), columns=FEATURE_NAMES)
        prediction = model.predict(scaled)[0]
        proba = model.predict_proba(scaled)[0] if hasattr(model, "predict_proba") else None

        st.divider()
        if prediction == 1 or str(prediction) == "Yes":
            st.error("### ⚠️ This customer is likely to CHURN")
        else:
            st.success("### ✅ This customer is likely to STAY")

        if proba is not None:
            classes = list(model.classes_)
            prob_df = pd.DataFrame({"Outcome": classes, "Probability": proba})
            st.bar_chart(prob_df.set_index("Outcome"))
            st.write(prob_df)

        # --- Risk factors present for this customer (from EDA insights) ---
        risk_factors = []
        if contract == "Month-to-month":
            risk_factors.append("Month-to-month contract")
        if tenure <= 12:
            risk_factors.append("Short tenure (≤ 12 months)")
        if monthly_charges > MEDIAN_MONTHLY_CHARGES:
            risk_factors.append("Above-median monthly charges")
        if internet_service == "Fiber optic":
            risk_factors.append("Fiber optic internet")
        if payment_method == "Electronic check":
            risk_factors.append("Electronic check payment")

        if risk_factors:
            st.write("**Known risk factors present for this customer:**")
            for rf in risk_factors:
                st.write(f"- {rf}")
        else:
            st.write("No common EDA-identified risk factors are present for this customer.")

        with st.expander("See computed feature values sent to the model"):
            st.dataframe(feature_row.T.rename(columns={0: "value"}))

    except Exception as e:
        st.exception(e)

st.divider()
st.caption(
    "⚠️ Categorical encoding is based on an assumed alphabetical label-encoding scheme "
    "(the original encoding step wasn't included in the uploaded files). "
    "If predictions look off, check the ENCODING_MAPS dictionary at the top of app.py "
    "against your actual training pipeline."
)
