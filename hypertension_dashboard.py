import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# Page Configuration
# ==============================
st.set_page_config(
    page_title="Hypertension Risk Dashboard",
    layout="wide"
)

# ==============================
# Load Data
# ==============================
@st.cache_data
def load_data():
    return pd.read_csv("hypertension_cleaned.csv")

df = load_data()

# ==============================
# Sidebar – Filters
# ==============================
st.sidebar.title("Filters")

age_range = st.sidebar.slider(
    "Age Range",
    int(df["Age"].min()),
    int(df["Age"].max()),
    (30, 70)
)

gender_filter = st.sidebar.multiselect(
    "Gender",
    options=df["Gender"].unique(),
    default=df["Gender"].unique()
)

df_filtered = df[
    (df["Age"].between(age_range[0], age_range[1])) &
    (df["Gender"].isin(gender_filter))
]

# ==============================
# Title & Disclaimer
# ==============================
st.title("Hypertension Risk Interpretation Dashboard")

st.warning(
    "⚠️ This dashboard presents **risk indicators and prevalence patterns** "
    "based on simulated data. It does **not** provide medical diagnosis or "
    "individual-level predictions."
)

# ==============================
# Overview Metrics
# ==============================
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Individuals", len(df_filtered))

with col2:
    st.metric(
        "Hypertension Prevalence (%)",
        round((df_filtered["Hypertension_binary"].mean() * 100), 2)
    )

with col3:
    st.metric(
        "Average Lifestyle Risk Score",
        round(df_filtered["Lifestyle_Risk_Score"].mean(), 2)
    )

# ==============================
# Age Distribution
# ==============================
st.subheader("Age Distribution")

fig, ax = plt.subplots()
sns.histplot(df_filtered["Age"], bins=30, kde=True, ax=ax)
ax.set_xlabel("Age")
ax.set_ylabel("Count")
st.pyplot(fig)

# ==============================
# Lifestyle Risk Score Analysis
# ==============================
st.subheader("Lifestyle Risk Score vs Hypertension Prevalence")

risk_prevalence = (
    df_filtered
    .groupby("Lifestyle_Risk_Score")["Hypertension_binary"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots()
sns.barplot(
    data=risk_prevalence,
    x="Lifestyle_Risk_Score",
    y="Hypertension_binary",
    ax=ax
)
ax.set_ylabel("Hypertension Prevalence")
ax.set_xlabel("Lifestyle Risk Score")
st.pyplot(fig)

# ==============================
# Risk Gradient Interpretation
# ==============================
st.subheader("Hypertension Risk Gradient")

risk_table = (
    df_filtered
    .groupby("Lifestyle_Risk_Score")
    .agg(
        Individuals=("Hypertension_binary", "count"),
        Hypertension_Prevalence=("Hypertension_binary", "mean")
    )
    .reset_index()
)

risk_table["Hypertension_Prevalence (%)"] = (
    risk_table["Hypertension_Prevalence"] * 100
).round(2)

st.dataframe(
    risk_table[[
        "Lifestyle_Risk_Score",
        "Individuals",
        "Hypertension_Prevalence (%)"
    ]]
)

# ==============================
# Smoking Status
# ==============================
st.subheader("Hypertension Prevalence by Smoking Status")

smoking_prev = (
    df_filtered
    .groupby("Smoking_Status")["Hypertension_binary"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots()
sns.barplot(
    data=smoking_prev,
    x="Smoking_Status",
    y="Hypertension_binary",
    ax=ax
)
ax.set_ylabel("Hypertension Prevalence")
st.pyplot(fig)

# ==============================
# Clinical Indicators Summary
# ==============================
st.subheader("Clinical Indicators and Hypertension Prevalence")

clinical_features = ["BMI_Category", "Medical_Risk_Score"]

for feature in clinical_features:
    fig, ax = plt.subplots()
    sns.barplot(
        data=df_filtered,
        x=feature,
        y="Hypertension_binary",
        ax=ax
    )
    ax.set_ylabel("Hypertension Prevalence")
    ax.set_title(f"Hypertension Prevalence by {feature.replace('_', ' ')}")
    st.pyplot(fig)


# ==============================
# Physical Activity
# ==============================
st.subheader("Hypertension Prevalence by Physical Activity Level")

activity_prev = (
    df_filtered
    .groupby("Physical_Activity_Level")["Hypertension_binary"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots()
sns.barplot(
    data=activity_prev,
    x="Physical_Activity_Level",
    y="Hypertension_binary",
    ax=ax
)
ax.set_ylabel("Hypertension Prevalence")
st.pyplot(fig)

# ==============================
# Stress Level
# ==============================
st.subheader("Hypertension Prevalence by Stress Level")

stress_prev = (
    df_filtered
    .groupby("Stress_Level")["Hypertension_binary"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots()
sns.lineplot(
    data=stress_prev,
    x="Stress_Level",
    y="Hypertension_binary",
    marker="o",
    ax=ax
)
ax.set_ylabel("Hypertension Prevalence")
st.pyplot(fig)

# ==============================
# Interpretation Section
# ==============================
st.subheader("How to Interpret This Dashboard")

st.markdown(
    """
    - The visualizations show **how often hypertension appears** within different groups.
    - Higher values indicate **greater observed prevalence**, not certainty of diagnosis.
    - Risk factors should be interpreted **collectively**, not in isolation.
    - This dashboard supports **risk awareness and screening**, not medical decisions.
    """
)

# ==============================
# Ethical Boundaries
# ==============================
st.subheader("What This Dashboard Does Not Do")

st.info(
    """
    • This dashboard does not diagnose hypertension.
    • It does not replace medical screening or blood pressure measurement.
    • It does not make individual-level predictions.
    • Observed prevalence does not imply causation.
    """
)

# ==============================
# Footer
# ==============================
st.markdown("---")
st.caption(
    "Hypertension Risk Dashboard | Academic ML Project | "
    "For educational and analytical purposes only"
)
