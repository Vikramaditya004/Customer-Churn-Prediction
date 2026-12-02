
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


artifact = load_model()

model = artifact["model"]
threshold = artifact["threshold"]

# --------------------------------------------------
# 3. APPLICATION HEADER
# --------------------------------------------------

st.title("📊 Customer Churn Prediction")

st.write(
    "Predict whether a telecom customer is likely to "
    "stay or leave the company using Machine Learning."
)

st.divider()

# --------------------------------------------------
# 4. CUSTOMER INPUT FORM
# --------------------------------------------------

st.subheader("Enter Customer Details")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    # Customer information
    with col1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Has Partner?",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Has Dependents?",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

    # Service information
    with col2:

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    # Additional information
    col3, col4 = st.columns(2)

    with col3:

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col4:

        st.info(
            "Tenure Group and Total Services "
            "will be calculated automatically."
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )

# --------------------------------------------------
# 5. INPUT VALIDATION
# --------------------------------------------------

if submitted:

    errors = []

    # Phone service validation
    if phone_service == "No" and multiple_lines != "No phone service":
        errors.append(
            "When Phone Service is No, Multiple Lines must be "
            "'No phone service'."
        )

    if phone_service == "Yes" and multiple_lines == "No phone service":
        errors.append(
            "When Phone Service is Yes, Multiple Lines cannot be "
            "'No phone service'."
        )

    # Internet service validation
    internet_features = {
        "Online Security": online_security,
        "Online Backup": online_backup,
        "Device Protection": device_protection,
        "Tech Support": tech_support,
        "Streaming TV": streaming_tv,
        "Streaming Movies": streaming_movies
    }

    if internet_service == "No":

        for feature_name, feature_value in internet_features.items():

            if feature_value != "No internet service":
                errors.append(
                    f"{feature_name} must be 'No internet service' "
                    "when Internet Service is No."
                )

    else:

        for feature_name, feature_value in internet_features.items():

            if feature_value == "No internet service":
                errors.append(
                    f"{feature_name} cannot be 'No internet service' "
                    "when Internet Service is available."
                )

    # Numeric validation
    if monthly_charges < 0:
        errors.append("Monthly Charges cannot be negative.")

    if total_charges < 0:
        errors.append("Total Charges cannot be negative.")

    # Display validation errors
    if errors:

        st.error("Please correct the following input errors:")

        for error in errors:
            st.write(f"- {error}")

    else:

        # --------------------------------------------------
        # 6. FEATURE ENGINEERING
        # --------------------------------------------------

        # Calculate TenureGroup
        if tenure <= 12:
            tenure_group = "New"

        elif tenure <= 24:
            tenure_group = "Short-term"

        elif tenure <= 48:
            tenure_group = "Medium-term"

        else:
            tenure_group = "Long-term"

        # Calculate TotalServices
        service_values = list(internet_features.values())

        total_services = sum(
            value == "Yes" for value in service_values
        )

        # --------------------------------------------------
        # 7. CREATE INPUT DATAFRAME
        # --------------------------------------------------

        input_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior_citizen,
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
            "TenureGroup": tenure_group,
            "TotalServices": total_services
        }])

        # --------------------------------------------------
        # 8. MAKE PREDICTION
        # --------------------------------------------------

        churn_probability = model.predict_proba(
            input_data
        )[0][1]

        prediction = int(
            churn_probability >= threshold
        )

        # --------------------------------------------------
        # 9. DISPLAY RESULTS
        # --------------------------------------------------

        st.divider()

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Churn Probability",
                f"{churn_probability * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Classification Threshold",
                f"{threshold:.2f}"
            )

        st.progress(float(churn_probability))

        if prediction == 1:

            st.error(
                "⚠️ Customer is predicted to CHURN."
            )

            st.warning(
                "Consider reviewing this customer's "
                "retention options."
            )

        else:

            st.success(
                "✅ Customer is predicted to STAY."
            )

        st.caption(
            "Prediction generated using the trained "
            "Random Forest model."
        )
