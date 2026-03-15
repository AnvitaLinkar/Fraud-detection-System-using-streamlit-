from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, precision_recall_curve, auc
import pandas as pd

class Evaluator:
    def __init__(self):
        self.results = {}

    def evaluate_model(self, model, X_test, y_test, model_name):
        """
        Evaluates a single model and returns metrics.
        """
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F1-Score': f1_score(y_test, y_pred, zero_division=0),
            'AUC': auc(*roc_curve(y_test, y_prob)[:2]) if hasattr(model, "predict_proba") else 0
        }
        
        self.results[model_name] = metrics
        return metrics, y_prob

    def compare_models(self):
        """Returns a DataFrame comparing all evaluated models."""
        return pd.DataFrame(self.results).T

    def get_best_model_by_f1(self):
        """Identifies the best model based on F1-Score."""
        df = self.compare_models()
        if df.empty:
            return None
        best_model_name = df['F1-Score'].idxmax()
        return best_model_name
