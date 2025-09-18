# =============================
# Streamlit Dashboard - Fixed Structure
# =============================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, precision_recall_curve
from imblearn.over_sampling import SMOTE
import shap

st.set_page_config(page_title="Credit Risk Dashboard", layout="wide")
st.title("💳 Credit Risk Prediction Dashboard")

# 1️⃣ Upload main dataset
uploaded_file = st.file_uploader("Upload your CSV file with 'default' column", type="csv")
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, low_memory=False)
    st.write("Dataset Preview:", df.head())

    # Clean 'emp_length'
    def convert_emp_length(val):
        if pd.isnull(val):
            return np.nan
        if '< 1 year' in val:
            return 0.5
        elif '10+' in val:
            return 10
        else:
            return float(val.strip().split()[0])

    if 'emp_length' in df.columns:
        df['emp_length'] = df['emp_length'].apply(convert_emp_length)

    # Encode categorical
    categorical_cols = ['home_ownership', 'purpose']
    df = pd.get_dummies(df, columns=[c for c in categorical_cols if c in df.columns], drop_first=True)

    # Check target
    if 'default' not in df.columns:
        st.error("Dataset must include 'default' column")
    else:
        # Prepare features & target
        X = df.drop('default', axis=1)
        y = df['default']

        numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = X.select_dtypes(include=['uint8']).columns.tolist()
        all_features = numeric_features + categorical_features

        # Preprocessing
        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), numeric_features),
            ('cat', 'passthrough', categorical_features)
        ])
        X_processed = preprocessor.fit_transform(X)
        X_processed_df = pd.DataFrame(X_processed, columns=all_features)

        # Apply SMOTE
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X_processed_df, y)

        # Train Logistic Regression
        log_reg = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
        log_reg.fit(X_res, y_res)

        # Threshold slider
        threshold = st.slider("Select Classification Threshold", 0.0, 1.0, 0.3, 0.01)

        # Predictions
        y_proba = log_reg.predict_proba(X_processed_df)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        # Metrics
        st.subheader("Classification Report")
        st.text(classification_report(y, y_pred))
        st.write("ROC AUC:", roc_auc_score(y, y_proba))

        # ROC curve
        plt.figure()
        fpr, tpr, _ = roc_curve(y, y_proba)
        plt.plot(fpr, tpr, label='Logistic Regression')
        plt.plot([0,1], [0,1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True)
        st.pyplot(plt)
        plt.clf()

        # Precision-Recall curve
        plt.figure()
        precision, recall, _ = precision_recall_curve(y, y_proba)
        plt.plot(recall, precision, label='Logistic Regression')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.grid(True)
        st.pyplot(plt)
        plt.clf()

        # SHAP for training dataset
        st.subheader("SHAP Feature Importance (Training Data)")
        explainer = shap.LinearExplainer(log_reg, X_res, feature_perturbation="correlation_dependent")
        shap_values = explainer.shap_values(X_processed_df)
        shap.summary_plot(shap_values, X_processed_df, plot_type="bar")
        st.pyplot(plt)
        plt.clf()

        # ------------------------------
        # 12️⃣ Predict New Borrower(s)
        # ------------------------------
        st.subheader("Predict New Borrower")
        uploaded_new = st.file_uploader("Upload new borrower CSV (without 'default')", type="csv", key="new")
        if uploaded_new is not None:
            new_df = pd.read_csv(uploaded_new, low_memory=False)
            st.write("New Borrower Preview:", new_df.head())

            # Preprocess new data
            if 'emp_length' in new_df.columns:
                new_df['emp_length'] = new_df['emp_length'].apply(convert_emp_length)

            # One-hot encode categorical
            for col in categorical_cols:
                if col in new_df.columns:
                    dummies = pd.get_dummies(new_df[col], prefix=col, drop_first=True)
                    new_df = pd.concat([new_df.drop(col, axis=1), dummies], axis=1)

            # Add missing columns
            for col in all_features:
                if col not in new_df.columns:
                    new_df[col] = 0
            new_df = new_df[all_features]

            # Scale
            new_processed = preprocessor.transform(new_df)
            new_processed_df = pd.DataFrame(new_processed, columns=all_features)

            # Predict
            new_proba = log_reg.predict_proba(new_processed_df)[:, 1]
            new_pred = (new_proba >= threshold).astype(int)
            new_df['Predicted_Default'] = new_pred
            new_df['Default_Probability'] = new_proba

            st.write("Predictions for New Borrowers:")
            st.dataframe(new_df)

            # SHAP for new borrowers
            st.subheader("SHAP Feature Importance for New Borrowers")
            explainer_new = shap.LinearExplainer(log_reg, X_res, feature_perturbation="correlation_dependent")
            shap_values_new = explainer_new.shap_values(new_processed_df)
            shap.summary_plot(shap_values_new, new_processed_df, plot_type="bar")
            st.pyplot(plt)
            plt.clf()
