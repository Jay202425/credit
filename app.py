"""
Credit Approval Prediction — Streamlit Dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ── Page config ─────────────────────────────────────────────
st.set_page_config(page_title="Credit Approval Predictor", page_icon="💳", layout="wide")

# ── Load artifacts ──────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    with open("model_meta.json") as f:
        meta = json.load(f)
    with open("confusion_matrix.json") as f:
        cm = json.load(f)
    results = pd.read_csv("model_results.csv")
    df = pd.read_csv("credit (3) (1).csv")
    return model, scaler, meta, cm, results, df

model, scaler, meta, cm, results_df, df = load_artifacts()

# ── Sidebar — Prediction ───────────────────────────────────
st.sidebar.header("🔮 Predict Credit Approval")
age = st.sidebar.slider("Age", int(df["age"].min()), int(df["age"].max()), 30)
income = st.sidebar.number_input("Income ($)", min_value=0.0, value=50000.0, step=1000.0)
years_at_job = st.sidebar.slider("Years at Job", int(df["years_at_job"].min()), int(df["years_at_job"].max()), 5)
credit_score = st.sidebar.slider("Credit Score", int(df["credit_score"].min()), int(df["credit_score"].max()), 600)
existing_cards = st.sidebar.slider("Existing Credit Cards", int(df["existing_credit_cards"].min()), int(df["existing_credit_cards"].max()), 2)

input_data = np.array([[age, income, years_at_job, credit_score, existing_cards]])
input_scaled = scaler.transform(input_data)
prediction = model.predict(input_scaled)[0]
probability = model.predict_proba(input_scaled)[0]

st.sidebar.markdown("---")
if prediction == 1:
    st.sidebar.success(f"✅ **Approved** (confidence: {probability[1]*100:.1f}%)")
else:
    st.sidebar.error(f"❌ **Rejected** (confidence: {probability[0]*100:.1f}%)")

# ── Main — Title ───────────────────────────────────────────
st.title("💳 Credit Approval Prediction Dashboard")
st.markdown(f"**Best Model:** `{meta['best_model']}` &nbsp;|&nbsp; **Dataset:** 1,000 records &nbsp;|&nbsp; **Features:** {', '.join(meta['features'])}")

# ── Tab layout ──────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Model Comparison", "📈 Dataset Overview", "🔍 Confusion Matrix", "📋 Raw Data"])

# ── Tab 1 — Model Comparison ───────────────────────────────
with tab1:
    st.subheader("Model Performance Comparison")
    st.dataframe(results_df.style.highlight_max(subset=["Test Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"], color="#90EE90"), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        models = results_df["Model"]
        x = np.arange(len(models))
        width = 0.35
        ax1.barh(x - width/2, results_df["Test Accuracy"], width, label="Test Accuracy", color="#4C78A8")
        ax1.barh(x + width/2, results_df["F1 Score"], width, label="F1 Score", color="#F58518")
        ax1.set_yticks(x)
        ax1.set_yticklabels(models, fontsize=9)
        ax1.set_xlabel("Score")
        ax1.set_title("Test Accuracy vs F1 Score")
        ax1.legend()
        ax1.set_xlim(0.5, 1.0)
        plt.tight_layout()
        st.pyplot(fig1)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.barh(models, results_df["ROC AUC"], color="#E45756")
        ax2.set_xlabel("ROC AUC")
        ax2.set_title("ROC AUC by Model")
        ax2.set_xlim(0.8, 1.0)
        plt.tight_layout()
        st.pyplot(fig2)

# ── Tab 2 — Dataset Overview ───────────────────────────────
with tab2:
    st.subheader("Dataset Statistics")
    st.dataframe(df.describe().T, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Target Distribution**")
        fig3, ax3 = plt.subplots()
        df["approved"].value_counts().plot.pie(
            labels=["Rejected (0)", "Approved (1)"],
            autopct="%1.1f%%", colors=["#E45756", "#4C78A8"], ax=ax3
        )
        ax3.set_ylabel("")
        st.pyplot(fig3)

    with col2:
        st.markdown("**Feature Correlation Heatmap**")
        fig4, ax4 = plt.subplots(figsize=(6, 5))
        sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=ax4)
        plt.tight_layout()
        st.pyplot(fig4)

    st.markdown("**Feature Distributions**")
    fig5, axes = plt.subplots(1, 5, figsize=(20, 4))
    for i, col in enumerate(meta["features"]):
        axes[i].hist(df[col], bins=30, edgecolor="black", alpha=0.7, color="#4C78A8")
        axes[i].set_title(col)
    plt.tight_layout()
    st.pyplot(fig5)

# ── Tab 3 — Confusion Matrix ──────────────────────────────
with tab3:
    st.subheader(f"Confusion Matrix — {meta['best_model']}")
    fig6, ax6 = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Rejected", "Approved"],
                yticklabels=["Rejected", "Approved"], ax=ax6)
    ax6.set_xlabel("Predicted")
    ax6.set_ylabel("Actual")
    plt.tight_layout()
    st.pyplot(fig6)

# ── Tab 4 — Raw Data ──────────────────────────────────────
with tab4:
    st.subheader("Raw Dataset")
    st.dataframe(df, use_container_width=True)
