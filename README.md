OM WABALE (omwabale_03)

# XAI Plug-in Tool: Model-Agnostic Explanations for Fraud Detection

A complete end-to-end Python project for fraud detection with Explainable AI (XAI).

## Features
- **Machine Learning Models**: Logistic Regression, Random Forest, XGBoost.
- **Data Handling**: Synthetic data generation, preprocessing, SMOTE for class imbalance.
- **Explainability**:
  - **LIME**: Local interpretable model-agnostic explanations.
  - **SHAP**: (Code included, currently disabled due to environment compatibility) Global and local explanations.
- **Dashboard**: Interactive Streamlit interface for model comparison and prediction explanation.

## Project Structure
- `main.py`: Data processing pipeline.
- `model.py`: Model definition and training.
- `evaluation.py`: Model evaluation metrics.
- `xai_engine.py`: Wrapper for SHAP and LIME.
- `dashboard.py`: Streamlit application.
- `generate_data.py`: Script to generate synthetic fraud dataset.
- `server/index.ts`: Entry point to launch Streamlit on Replit.

## How to Run
The application starts automatically on Replit.

To run manually:
1. Install dependencies (handled by Replit/uv).
2. Generate data:
   ```bash
   python generate_data.py
   ```
3. Run Streamlit:
   ```bash
   streamlit run dashboard.py
   ```
