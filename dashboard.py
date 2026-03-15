import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from main import DataProcessor
from model import ModelManager
from evaluation import Evaluator
from xai_engine import XAIEngine
import streamlit.components.v1 as components
import os

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not available in dashboard.")

# --- Configuration ---
st.set_page_config(page_title="Fraud Detection XAI Tool", layout="wide")

# --- Helper Functions ---
@st.cache_resource
def load_and_train_pipeline():
    # 1. Load Data
    data_path = 'fraud_dataset.csv'
    if not os.path.exists(data_path):
        # generate dummy data if not exists
        from generate_data import generate_dummy_data
        generate_dummy_data(data_path)
    
    dp = DataProcessor()
    df = dp.load_data(data_path)
    X, y = dp.preprocess(df)
    X_train, X_test, y_train, y_test = dp.split_and_balance(X, y)
    
    # 2. Train Models
    mm = ModelManager()
    mm.train_all(X_train, y_train)
    
    # 3. Evaluate Models
    evaluator = Evaluator()
    results_df = pd.DataFrame()
    roc_data = {}
    pr_data = {}
    
    for name, model in mm.trained_models.items():
        metrics, y_prob = evaluator.evaluate_model(model, X_test, y_test, name)
        roc_data[name] = y_prob
        
    results_df = evaluator.compare_models()
    best_model_name = evaluator.get_best_model_by_f1()
    mm.set_best_model(best_model_name)
    
    return dp, mm, evaluator, X_test, y_test, results_df, roc_data

# --- Main Dashboard ---

st.title("🕵️‍♂️ XAI Plug-in: Fraud Detection Explainer")
st.markdown("""
### 🏗️ How it Works
1.  **Data Processing**: Loads the transaction dataset, encodes categorical values (like Payment Method), and handles class imbalance using **SMOTE** to ensure the model learns from rare fraud cases.
2.  **Multi-Model Training**: Automatically trains **Logistic Regression**, **Random Forest**, and **XGBoost**.
3.  **Auto-Selection**: Compares all models using **F1-Score** (best for imbalanced fraud data) and selects the champion for predictions.
4.  **XAI Engine**:
    *   **LIME (Local)**: Perturbs the specific transaction to see which features changed the prediction.
    *   **SHAP (Global/Local)**: Uses game theory to distribute "credit" among features for the final score.
""")

st.markdown("---")

# Load Pipeline
with st.spinner("Training models and initializing XAI engine..."):
    dp, mm, evaluator, X_test, y_test, results_df, roc_data = load_and_train_pipeline()

# Sidebar - Model Performance
st.sidebar.header("Model Performance")
st.sidebar.dataframe(results_df.style.highlight_max(axis=0, subset=['F1-Score', 'Accuracy', 'AUC']))

st.sidebar.header("Best Model")
st.sidebar.success(f"Selected: {mm.best_model_name}")

# Main Content
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📊 Model Comparison (ROC Curves)")
    fig_roc, ax_roc = plt.subplots(figsize=(10, 6))
    from sklearn.metrics import roc_curve, auc
    for name, y_prob in roc_data.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')
    ax_roc.plot([0, 1], [0, 1], 'k--')
    ax_roc.set_xlabel('False Positive Rate')
    ax_roc.set_ylabel('True Positive Rate')
    ax_roc.set_title('ROC Curve Comparison')
    ax_roc.legend(loc="lower right")
    st.pyplot(fig_roc)

with col2:
    st.subheader("🧪 Select Transaction")
    
    # Filtering options for better interactivity
    filter_type = st.radio("Filter transactions by:", ["All", "Fraud Only", "Normal Only"], horizontal=True)
    
    test_display = X_test.copy()
    test_display['Actual Label'] = y_test.values
    
    if filter_type == "Fraud Only":
        available_indices = test_display[test_display['Actual Label'] == 1].index
    elif filter_type == "Normal Only":
        available_indices = test_display[test_display['Actual Label'] == 0].index
    else:
        available_indices = test_display.index

    selected_index = st.selectbox(
        "Select a Transaction Index (Test Set)", 
        options=available_indices[:200]
    )
    
    selected_row = X_test.loc[selected_index]
    actual_label = y_test.loc[selected_index]
    
    st.write("**Transaction Details:**")
    # Show more detailed version of the row
    st.json(selected_row.to_dict())
    
    st.metric("Actual Label", "FRAUD" if actual_label == 1 else "Normal", delta_color="inverse")

# --- Prediction & Explanation ---
st.markdown("---")
st.header("🧠 Prediction & Explanation")

best_model = mm.best_model
prediction = best_model.predict([selected_row])[0]
prob = best_model.predict_proba([selected_row])[0][1]

pred_col, prob_col = st.columns(2)
pred_col.metric("Model Prediction", "FRAUD" if prediction == 1 else "Normal", delta="Risk Detected" if prediction==1 else "Safe")
prob_col.metric("Fraud Probability", f"{prob:.2%}")

# Initialize XAI Engine for the best model
# Determine model type for SHAP
model_type = 'generic'
if 'XGB' in mm.best_model_name or 'Forest' in mm.best_model_name:
    model_type = 'tree'
elif 'Logistic' in mm.best_model_name:
    model_type = 'linear'

xai = XAIEngine(best_model, X_test, dp.feature_columns, model_type=model_type)

tab1, tab2, tab3 = st.tabs(["LIME Explanation", "SHAP Force Plot", "Global Feature Importance"])

with tab1:
    st.subheader("LIME (Local Interpretable Model-agnostic Explanations)")
    st.info("💡 **LIME** works by creating a 'surrogate' model around this specific transaction. It answers: 'If I slightly change the transaction amount or location, how much does the fraud probability change?'")
    
    lime_exp = xai.get_lime_explanation(selected_row.values)
    # Display LIME as pyplot figure
    fig_lime = lime_exp.as_pyplot_figure()
    st.pyplot(fig_lime)
    
    with st.expander("See Feature Influence Table"):
        st.write(lime_exp.as_list())

with tab2:
    st.subheader("SHAP Local Explanation (Force Plot)")
    if SHAP_AVAILABLE:
        st.info("💡 **SHAP Force Plots** show the 'push and pull' of each feature. Red arrows push the probability higher (towards fraud), while blue arrows pull it lower.")
        st.markdown("Visualizes how each feature pushes the prediction from the base value.")
        try:
            # We need to render JS for SHAP force plot. 
            # Streamlit doesn't natively support the interactive JS force plot easily without creating a component or html file.
            # However, matplotlib version is static but easier to embed.
            fig_shap = xai.get_shap_force_plot(selected_row.values)
            if fig_shap:
                st.pyplot(fig_shap)
            else:
                st.warning("SHAP force plot not available.")
        except Exception as e:
            st.error(f"Could not generate SHAP force plot: {e}")
    else:
        st.warning("SHAP library not installed. Cannot generate Force Plot.")

with tab3:
    st.subheader("Global Feature Importance (SHAP Summary)")
    if SHAP_AVAILABLE:
        st.markdown("Overall importance of features across a sample of the test set.")
        
        # Use a sample of X_test for summary plot to save time
        X_sample = X_test.sample(min(100, len(X_test)))
        fig_summary = xai.get_shap_summary_plot(X_sample)
        if fig_summary:
            st.pyplot(fig_summary)
        else:
            st.warning("SHAP summary plot not available.")
    else:
        st.warning("SHAP library not installed. Cannot generate Summary Plot.")

st.markdown("---")
st.caption("Built with Streamlit • Scikit-Learn • SHAP • LIME")
