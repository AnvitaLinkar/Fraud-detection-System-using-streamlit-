import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import pickle

class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        self.target_column = 'Fraudulent' # Updated to match user dataset

    def load_data(self, filepath):
        """Loads data from CSV."""
        try:
            df = pd.read_csv(filepath)
            return df
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")

    def preprocess(self, df, target_col='Fraudulent'):
        """
        Handles categorical encoding and scaling.
        Returns X (features) and y (target).
        """
        self.target_column = target_col
        df = df.copy()
        
        # Drop ID columns that don't contribute to prediction
        cols_to_drop = [c for c in ['Transaction_ID', 'User_ID'] if c in df.columns]
        df = df.drop(columns=cols_to_drop)
        
        # Handle missing values
        df = df.dropna()

        # Separate features and target
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset")
        
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Identify categorical columns
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns
        
        # Label Encoding for categorical features
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders[col] = le
            
        self.feature_columns = X.columns.tolist()
        
        return X, y

    def split_and_balance(self, X, y, test_size=0.2, random_state=42):
        """
        Splits data and applies SMOTE to training set only.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scaling
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Apply SMOTE to training data only
        smote = SMOTE(random_state=random_state)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
        
        # Convert back to DataFrame for consistency in later steps (optional, but helps with names)
        X_train_resampled = pd.DataFrame(X_train_resampled, columns=self.feature_columns)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=self.feature_columns)

        return X_train_resampled, X_test_scaled, y_train_resampled, y_test

    def save_preprocessor(self, filepath='preprocessor.pkl'):
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load_preprocessor(filepath='preprocessor.pkl'):
        with open(filepath, 'rb') as f:
            return pickle.load(f)
