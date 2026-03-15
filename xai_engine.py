try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not available. Skipping SHAP initialization.")

import lime
import lime.lime_tabular
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class XAIEngine:
    def __init__(self, model, X_train, feature_names, model_type='tree'):
        """
        Initialize XAI Engine.
        model: Trained model object
        X_train: Training data (numpy array or dataframe) used for initializing explainers
        feature_names: List of feature names
        model_type: 'tree' for RF/XGBoost, 'linear' for Logistic Regression, 'generic' for others
        """
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.model_type = model_type
        self.shap_explainer = None
        self.lime_explainer = None
        
        self._initialize_explainers()

    def _initialize_explainers(self):
        # SHAP Explainer
        if SHAP_AVAILABLE:
            background = self.X_train
            if isinstance(background, pd.DataFrame):
                background = background.values
                
            # Limit background samples for performance if dataset is large
            if len(background) > 100:
                background = shap.sample(background, 100)

            if self.model_type == 'tree':
                # TreeExplainer is optimized for trees
                try:
                    self.shap_explainer = shap.TreeExplainer(self.model)
                except:
                    # Fallback if model not supported by TreeExplainer (e.g. pipeline)
                    self.shap_explainer = shap.KernelExplainer(self.model.predict_proba, background)
            elif self.model_type == 'linear':
                self.shap_explainer = shap.LinearExplainer(self.model, background)
            else:
                self.shap_explainer = shap.KernelExplainer(self.model.predict_proba, background)

        # LIME Explainer
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=np.array(self.X_train),
            feature_names=self.feature_names,
            class_names=['Not Fraud', 'Fraud'],
            mode='classification'
        )

    def get_shap_values(self, X_instance):
        """Calculate SHAP values for a specific instance or instances."""
        if not SHAP_AVAILABLE or self.shap_explainer is None:
            return None

        shap_values = self.shap_explainer.shap_values(X_instance)
        
        # Handle different return types from shap_values (list for classification vs array)
        if isinstance(shap_values, list):
            # For binary classification, we usually want the values for class 1 (Fraud)
            return shap_values[1]
        return shap_values

    def get_shap_summary_plot(self, X_sample):
        """Generates SHAP summary plot."""
        if not SHAP_AVAILABLE:
            return None
        shap_values = self.get_shap_values(X_sample)
        fig = plt.figure()
        shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names, show=False)
        return fig

    def get_shap_force_plot(self, X_instance_values):
        """Generates SHAP force plot for a single instance."""
        if not SHAP_AVAILABLE:
            return None
        # Force plot requires base value and shap values
        # This returns a JS visualization, usually handled specifically in Streamlit
        shap_values = self.get_shap_values(X_instance_values.reshape(1, -1))
        
        expected_value = self.shap_explainer.expected_value
        if isinstance(expected_value, list) or isinstance(expected_value, np.ndarray):
             if len(expected_value) > 1:
                expected_value = expected_value[1]
             else:
                expected_value = expected_value[0]

        return shap.force_plot(
            expected_value, 
            shap_values[0], 
            X_instance_values, 
            feature_names=self.feature_names,
            matplotlib=True,
            show=False
        )

    def get_lime_explanation(self, X_instance_values):
        """Generates LIME explanation for a single instance."""
        exp = self.lime_explainer.explain_instance(
            X_instance_values, 
            self.model.predict_proba, 
            num_features=10
        )
        return exp
