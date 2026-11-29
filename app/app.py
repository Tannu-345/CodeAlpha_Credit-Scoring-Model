"""Streamlit Interactive Prediction Dashboard for Credit Scoring Model.

Academic Prototype Demonstration Application.
Strictly for educational demonstration and evaluation.
Does NOT store, collect, or transmit personal applicant information.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd

# Setup project root in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.predict import (
    load_model_bundle,
    predict_applicant,
    VALID_CATEGORIES,
    NUMERICAL_RANGES,
)

# Page configuration
st.set_page_config(
    page_title="Credit Scoring Demonstration Dashboard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_cached_bundle():
    """Load model artifact bundle once and cache in memory."""
    return load_model_bundle()


# --- HEADER & DISCLAIMER ---
st.title("💳 Credit Scoring Model: Creditworthiness Prediction Dashboard")
st.caption("Supervised Machine Learning System — Academic Prototype Demonstration")

with st.expander("⚠️ Critical Academic Notice & Responsible Use Disclaimer", expanded=True):
    st.markdown(
        """
        - **Academic Prototype Only:** This application is strictly an educational tool developed for model comparison, evaluation, and algorithmic demonstration.
        - **Not for Real Lending:** This system is **not** an authoritative lending decision engine and must **never** be used to approve, reject, or price loans for real-world individuals.
        - **Historical Data Context:** Trained on the 1994 UCI Statlog German Credit dataset (1,000 historical records in Deutsche Mark).
        - **Bias & Protected Attributes Notice:** Predictions reflect historical patterns and biases. Real-world credit decisioning on protected attributes (such as sex, personal status, or nationality) is strictly prohibited or regulated under international fair lending laws (e.g., Equal Credit Opportunity Act, GDPR).
        - **Privacy Protection:** This app runs locally. No applicant data or inputs are saved, stored in a database, or transmitted over external networks.
        """
    )

# --- LOAD MODEL ARTIFACT ---
try:
    bundle = get_cached_bundle()
    default_thresh = float(bundle.get("selected_threshold", 0.25))
    model_name = bundle.get("model_name", "Tuned Random Forest")
except Exception as e:
    st.error(f"Failed to load model pipeline artifact: {e}")
    st.stop()

# --- SIDEBAR CONTROLS ---
st.sidebar.header("⚙️ Operational Controls")
st.sidebar.markdown(f"**Loaded Pipeline:** `{model_name}`")

operating_threshold = st.sidebar.slider(
    "Decision Threshold (Bad-Risk Cutoff)",
    min_value=0.10,
    max_value=0.90,
    value=default_thresh,
    step=0.05,
    help="Default threshold is 0.25 based on the official 5:1 asymmetric misclassification cost matrix (5*FN + 1*FP).",
)

st.sidebar.markdown("---")
st.sidebar.subheader("Understanding the Threshold Trade-Off")
st.sidebar.info(
    f"""
    **Current Operating Threshold:** `{operating_threshold:.2f}`

    - **Lowering the threshold (< 0.50):** Catches more Bad-risk loans (reduces costly **False Negatives**), but increases false alarms on Good applicants (**False Positives**).
    - **Raising the threshold (> 0.50):** Requires higher certainty to flag high risk. Approves more applicants but misses defaults (increases **False Negatives**, each costing 5x).
    
    *Changing the threshold re-evaluates risk classification dynamically without retraining the model.*
    """
)

# Preset Demo Applicant Profiles
st.sidebar.markdown("---")
st.sidebar.subheader("Load Demo Profiles")
demo_choice = st.sidebar.selectbox(
    "Select a pre-filled profile for demonstration:",
    ["Custom Input", "Low-Risk Profile (A14/Good Savings)", "High-Risk Profile (A11/Overdrawn)"],
)

# Initialize defaults
if demo_choice == "Low-Risk Profile (A14/Good Savings)":
    default_chk = "A14"  # no checking account
    default_duration = 12
    default_history = "A32"  # existing credits paid duly
    default_purpose = "A43"  # radio/tv
    default_amount = 1500
    default_savings = "A64"  # >= 1000 DM
    default_emp = "A75"  # >= 7 years
    default_install_rate = 2
    default_sex = "A93"  # male single
    default_debtors = "A101"  # none
    default_residence = 3
    default_property = "A121"  # real estate
    default_age = 42
    default_plans = "A143"  # none
    default_housing = "A152"  # own
    default_existing = 1
    default_job = "A173"  # skilled
    default_people = 1
    default_phone = "A192"  # yes
    default_foreign = "A202"  # no
elif demo_choice == "High-Risk Profile (A11/Overdrawn)":
    default_chk = "A11"  # < 0 DM
    default_duration = 36
    default_history = "A31"  # all credits at bank paid duly
    default_purpose = "A40"  # new car
    default_amount = 6000
    default_savings = "A61"  # < 100 DM
    default_emp = "A72"  # < 1 year
    default_install_rate = 4
    default_sex = "A92"  # female
    default_debtors = "A101"  # none
    default_residence = 1
    default_property = "A124"  # unknown / no property
    default_age = 23
    default_plans = "A141"  # bank
    default_housing = "A151"  # rent
    default_existing = 1
    default_job = "A172"  # unskilled
    default_people = 1
    default_phone = "A191"  # none
    default_foreign = "A201"  # yes
else:
    default_chk = "A12"
    default_duration = 24
    default_history = "A32"
    default_purpose = "A40"
    default_amount = 2500
    default_savings = "A61"
    default_emp = "A73"
    default_install_rate = 3
    default_sex = "A93"
    default_debtors = "A101"
    default_residence = 2
    default_property = "A123"
    default_age = 30
    default_plans = "A143"
    default_housing = "A152"
    default_existing = 1
    default_job = "A173"
    default_people = 1
    default_phone = "A191"
    default_foreign = "A201"

# --- MAIN INPUT FORM ---
st.subheader("📋 Applicant Financial and Credit Attributes")
st.write("All categories match the verified UCI Statlog German Credit dataset dictionary.")

with st.form("applicant_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 🏦 Account & Banking")
        chk_options = list(VALID_CATEGORIES["status_checking"].keys())
        status_checking = st.selectbox(
            "Status of Checking Account",
            options=chk_options,
            index=chk_options.index(default_chk),
            format_func=lambda x: f"{x}: {VALID_CATEGORIES['status_checking'][x]}",
        )

        sav_options = list(VALID_CATEGORIES["savings_account"].keys())
        savings_account = st.selectbox(
            "Savings Account / Bonds",
            options=sav_options,
            index=sav_options.index(default_savings),
            format_func=lambda x: f"{x}: {VALID_CATEGORIES['savings_account'][x]}",
        )

        hist_options = list(VALID_CATEGORIES["credit_history"].keys())
        credit_history = st.selectbox(
            "Credit History Track Record",
            options=hist_options,
            index=hist_options.index(default_history),
            format_func=lambda x: f"{x}: {VALID_CATEGORIES['credit_history'][x]}",
        )

        existing_credits = st.number_input(
            "Existing Credits at this Bank",
            min_value=1,
            max_value=10,
            value=default_existing,
            step=1,
            help="Documented dataset range: 1 to 4 credits",
        )

    with col2:
        st.markdown("#### 💰 Loan Details")
        duration_months = st.number_input(
            "Loan Duration (Months)",
            min_value=4,
            max_value=120,
            value=default_duration,
            step=1,
            help="Documented dataset range: 4 to 72 months",
        )

        credit_amount = st.number_input(
            "Credit Amount (DM)",
            min_value=250,
            max_value=50000,
            value=default_amount,
            step=50,
            help="Documented dataset range: 250 to 18,424 DM",
        )

        installment_rate = st.selectbox(
            "Installment Rate (% of disposable income)",
            options=[1, 2, 3, 4],
            index=[1, 2, 3, 4].index(default_install_rate),
            help="Documented categories: 1, 2, 3, 4%",
        )

        purpose_options = list(VALID_CATEGORIES["purpose"].keys())
        purpose = st.selectbox(
            "Loan Purpose",
            options=purpose_options,
            index=purpose_options.index(default_purpose),
            format_func=lambda x: f"{x}: {VALID_CATEGORIES['purpose'][x]}",
        )

        plans_options = list(VALID_CATEGORIES["other_installment_plans"].keys())
        other_installment_plans = st.selectbox(
            "Other Installment Plans",
            options=plans_options,
            index=plans_options.index(default_plans),
            format_func=lambda x: f"{x}: {VALID_CATEGORIES['other_installment_plans'][x]}",
        )

    with col3:
        st.markdown("#### 👤 Applicant Profile & Residence")
        age_years = st.number_input(
            "Age (Years)",
            min_value=18,
            max_value=100,
            value=default_age,
            step=1,
            help="Documented dataset range: 19 to 75 years",
        )

        emp_options = list(VALID_CATEGORIES["employment_since"].keys())
        employment_since = st.selectbox(
            "Present Employment Tenure",
            options=emp_options,
            index=emp_options.index(default_emp),
            format_func=lambda x: f"{x}: {VALID_CATEGORIES['employment_since'][x]}",
        )

        housing_options = list(VALID_CATEGORIES["housing"].keys())
        housing = st.selectbox(
            "Housing Arrangement",
            options=housing_options,
            index=housing_options.index(default_housing),
            format_func=lambda x: f"{x}: {VALID_CATEGORIES['housing'][x]}",
        )

        property_options = list(VALID_CATEGORIES["property"].keys())
        property_val = st.selectbox(
            "Most Valuable Property Owned",
            options=property_options,
            index=property_options.index(default_property),
            format_func=lambda x: f"{x}: {VALID_CATEGORIES['property'][x]}",
        )

        debtor_options = list(VALID_CATEGORIES["other_debtors"].keys())
        other_debtors = st.selectbox(
            "Other Debtors / Guarantors",
            options=debtor_options,
            index=debtor_options.index(default_debtors),
            format_func=lambda x: f"{x}: {VALID_CATEGORIES['other_debtors'][x]}",
        )

    # Additional attributes in expandable row
    with st.expander("Additional Attributes (Residence, Maintenance, Contact, Demographics)"):
        c4, c5, c6, c7 = st.columns(4)
        with c4:
            residence_since = st.selectbox(
                "Present Residence Since (Years)",
                options=[1, 2, 3, 4],
                index=[1, 2, 3, 4].index(default_residence),
            )
        with c5:
            people_liable = st.selectbox(
                "Dependents Liable for Maintenance",
                options=[1, 2],
                index=[1, 2].index(default_people),
            )
        with c6:
            job_options = list(VALID_CATEGORIES["job"].keys())
            job = st.selectbox(
                "Job Qualification Level",
                options=job_options,
                index=job_options.index(default_job),
                format_func=lambda x: f"{x}: {VALID_CATEGORIES['job'][x]}",
            )
        with c7:
            telephone_options = list(VALID_CATEGORIES["telephone"].keys())
            telephone = st.selectbox(
                "Telephone Registered",
                options=telephone_options,
                index=telephone_options.index(default_phone),
                format_func=lambda x: f"{x}: {VALID_CATEGORIES['telephone'][x]}",
            )

        # Sensitive historical attributes clearly marked
        st.markdown("##### ⚖️ Fairness & Ethical Considerations (Historical Dataset Fields)")
        st.info(
            """
            The fields below are included solely because they are part of the 1994 German Credit schema.
            - **Fairness & Regulatory Warning:** In real-world credit underwriting, utilizing personal status, sex, 
              marital status, age, or nationality to decide creditworthiness raises profound ethical concerns and is 
              strictly prohibited or regulated by fair lending laws (such as the US Equal Credit Opportunity Act, 
              Fair Housing Act, and EU GDPR / AI Act).
            - **Causality Disclaimer:** Statistical correlations present in 1994 historical records do not reflect 
              inherent financial character or creditworthiness.
            """
        )
        s1, s2 = st.columns(2)
        with s1:
            sex_options = list(VALID_CATEGORIES["personal_status_sex"].keys())
            personal_status_sex = st.selectbox(
                "Personal Status & Sex (Historical Dataset Field)",
                options=sex_options,
                index=sex_options.index(default_sex),
                format_func=lambda x: f"{x}: {VALID_CATEGORIES['personal_status_sex'][x]}",
            )
        with s2:
            foreign_options = list(VALID_CATEGORIES["foreign_worker"].keys())
            foreign_worker = st.selectbox(
                "Foreign Worker Status (Historical Dataset Field)",
                options=foreign_options,
                index=foreign_options.index(default_foreign),
                format_func=lambda x: f"{x}: {VALID_CATEGORIES['foreign_worker'][x]}",
            )

    submit_button = st.form_submit_button("⚡ Evaluate Creditworthiness", use_container_width=True)

# --- PREDICTION EXECUTION & DISPLAY ---
if submit_button:
    applicant_payload = {
        "status_checking": status_checking,
        "duration_months": int(duration_months),
        "credit_history": credit_history,
        "purpose": purpose,
        "credit_amount": int(credit_amount),
        "savings_account": savings_account,
        "employment_since": employment_since,
        "installment_rate": int(installment_rate),
        "personal_status_sex": personal_status_sex,
        "other_debtors": other_debtors,
        "residence_since": int(residence_since),
        "property": property_val,
        "age_years": int(age_years),
        "other_installment_plans": other_installment_plans,
        "housing": housing,
        "existing_credits": int(existing_credits),
        "job": job,
        "people_liable": int(people_liable),
        "telephone": telephone,
        "foreign_worker": foreign_worker,
    }

    # Out-of-distribution checks against training data observed ranges
    ood_warnings = []
    if int(duration_months) > 72:
        ood_warnings.append(f"Loan duration ({duration_months} mos) exceeds the maximum training-data duration (72 mos).")
    if int(credit_amount) > 18424:
        ood_warnings.append(f"Credit amount ({credit_amount:,} DM) exceeds the maximum training-data amount (18,424 DM).")
    if int(age_years) > 75:
        ood_warnings.append(f"Applicant age ({age_years} yrs) exceeds the maximum training-data age (75 yrs).")
    if int(existing_credits) > 4:
        ood_warnings.append(f"Existing credits ({existing_credits}) exceeds the maximum observed count in training data (4).")

    if ood_warnings:
        with st.warning("⚠️ Out-of-Distribution Warning: Input values exceed observed historical training ranges"):
            for w in ood_warnings:
                st.write(f"- {w}")
            st.caption("The model will still generate a mathematical prediction, but generalization reliability may be degraded.")

    try:
        result = predict_applicant(applicant_payload, threshold=operating_threshold, bundle=bundle)

        st.markdown("---")
        st.subheader("🎯 Assessment Results")

        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            if result["risk_code"] == 1:
                st.error("### ⚠️ Predicted: Bad Credit Risk")
                st.markdown("**Higher probability of repayment difficulty or default.**")
            else:
                st.success("### ✅ Predicted: Good Credit Risk")
                st.markdown("**Higher probability of timely repayment.**")

        with res_col2:
            st.metric(
                label="Estimated Bad-Risk Probability",
                value=f"{result['p_bad'] * 100:.1f}%",
                delta=f"{(result['p_bad'] - operating_threshold) * 100:+.1f}% vs Threshold",
                delta_color="inverse",
            )
            st.caption(f"Estimated Good-Risk Probability: **{result['p_good'] * 100:.1f}%**")

        with res_col3:
            st.metric(
                label="Operating Decision Threshold",
                value=f"{result['threshold_used']:.2f}",
                help="Applicants with p(Bad) >= threshold are classified as Bad Risk.",
            )
            if operating_threshold == default_thresh:
                st.caption("✅ Using optimal asymmetric cost threshold (0.25).")
            else:
                st.caption(f"Custom user-adjusted threshold ({operating_threshold:.2f}).")

        # Visual Probability Bar
        st.markdown("#### Probability Distribution")
        prog_df = pd.DataFrame(
            {
                "Risk Category": ["Good Risk (0)", "Bad Risk (1)"],
                "Probability": [result["p_good"], result["p_bad"]],
            }
        )
        st.bar_chart(prog_df.set_index("Risk Category"), horizontal=True)

        # Technical context explanation
        st.info(
            f"""
            **How this decision was formed:**
            The model pipeline calculated an estimated Bad-Risk probability of **{result['p_bad'] * 100:.1f}%**.
            Because this probability is **{'greater than or equal to' if result['risk_code'] == 1 else 'less than'}**
            the operating threshold of **{operating_threshold:.2f}**, the applicant is categorized as **{result['risk_label']}**.
            
            Under the official 5:1 asymmetric cost matrix ($5 \\times \\text{{FN}} + 1 \\times \\text{{FP}}$),
            the threshold is calibrated to 0.25 to prioritize default prevention.
            """
        )

    except Exception as err:
        st.error(f"Prediction Error: {err}")
