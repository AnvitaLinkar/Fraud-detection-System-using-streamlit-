# Step-by-Step Setup Guide for XAI Fraud Detection Project

This guide provides all the commands used to set up and run the XAI Fraud Detection project.

## Prerequisites

- Python 3.10+ (Python 3.13.4 was used in this setup)
- pip (Python package installer)

## Step-by-Step Commands

### Step 1: Navigate to Project Directory
```powershell
cd "c:\Users\Rajesh\Downloads\XAI-Fraud-Insight\XAI-Fraud-Insight"
```

### Step 2: Verify Python Installation
```powershell
python --version
```
**Expected Output:** `Python 3.13.4` (or similar)

### Step 3: Verify pip Installation
```powershell
pip --version
```
**Expected Output:** `pip 25.1.1` (or similar)

### Step 4: Install Python Dependencies

#### Option A: Install from requirements.txt (Recommended)
```powershell
pip install -r requirements.txt
```

#### Option B: Install packages individually
```powershell
pip install imbalanced-learn>=0.14.1 lime>=0.2.0.1 matplotlib>=3.10.8 numpy>=2.2.6 pandas>=2.3.3 scikit-learn>=1.7.2 seaborn>=0.13.2 streamlit>=1.54.0 xgboost>=3.2.0
```

**Note:** This step may take several minutes as it downloads and installs all required packages.

### Step 5: Generate Dataset (if needed)

Check if dataset exists:
```powershell
if (Test-Path "fraud_dataset.csv") { Write-Host "Dataset exists" } else { Write-Host "Dataset not found, generating..." ; python generate_data.py }
```

If dataset doesn't exist, generate it:
```powershell
python generate_data.py
```

**Expected Output:** `Generated fraud_dataset.csv with 1000 samples matching your attributes.`

### Step 6: Run Streamlit Dashboard

```powershell
python -m streamlit run dashboard.py
```

**Expected Output:**
```
You can now view your Streamlit app in your browser.

Local URL: http://localhost:5000
Network URL: http://192.168.0.116:5000
```

### Step 7: Access the Dashboard

Open your web browser and navigate to:
- **Local URL:** http://localhost:5000
- Or use the Network URL shown in the terminal output

## Project Structure

- `dashboard.py` - Main Streamlit application
- `main.py` - Data processing pipeline
- `model.py` - Model definitions (Logistic Regression, Random Forest, XGBoost)
- `evaluation.py` - Model evaluation metrics
- `xai_engine.py` - XAI explanations (LIME, SHAP)
- `generate_data.py` - Synthetic fraud dataset generator
- `fraud_dataset.csv` - Transaction dataset
- `requirements.txt` - Python dependencies

## Features

The dashboard provides:
1. **Model Comparison** - Compare Logistic Regression, Random Forest, and XGBoost
2. **Model Performance** - View accuracy, F1-score, AUC metrics
3. **Interactive Predictions** - Select transactions and get fraud predictions
4. **XAI Explanations**:
   - **LIME** - Local interpretable model-agnostic explanations
   - **SHAP** - SHapley Additive exPlanations (if available)

## Troubleshooting

### Issue: Streamlit not found
**Solution:** Make sure Streamlit is installed:
```powershell
pip install streamlit
```

### Issue: Port already in use
**Solution:** Use a different port:
```powershell
python -m streamlit run dashboard.py --server.port 8502
```

### Issue: Module not found errors
**Solution:** Reinstall dependencies:
```powershell
pip install -r requirements.txt --upgrade
```

### Issue: Dataset not found
**Solution:** Generate the dataset:
```powershell
python generate_data.py
```

## Stopping the Dashboard

To stop the Streamlit server:
- Press `Ctrl+C` in the terminal where Streamlit is running
- Or close the terminal window

## Additional Notes

- The dashboard automatically trains models on first load (may take a minute)
- Models are cached for faster subsequent loads
- SHAP visualizations require the `shap` library (optional, currently disabled in code)
- The project uses Python 3.10+ but was tested with Python 3.13.4

## Summary of All Commands

```powershell
# 1. Navigate to project
cd "c:\Users\Rajesh\Downloads\XAI-Fraud-Insight\XAI-Fraud-Insight"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate dataset (if needed)
python generate_data.py

# 4. Run dashboard
python -m streamlit run dashboard.py
```

Then open http://localhost:5000 in your browser!
