from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import pickle

class ModelManager:
    def __init__(self):
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
        }
        self.trained_models = {}
        self.best_model_name = None
        self.best_model = None

    def train_all(self, X_train, y_train):
        """Trains all defined models."""
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
        print("All models trained.")

    def get_model(self, name):
        return self.trained_models.get(name)

    def set_best_model(self, name):
        if name in self.trained_models:
            self.best_model_name = name
            self.best_model = self.trained_models[name]
        else:
            raise ValueError(f"Model {name} not found or not trained.")

    def save_models(self, filepath='models.pkl'):
        with open(filepath, 'wb') as f:
            pickle.dump(self.trained_models, f)

    def load_models(self, filepath='models.pkl'):
        with open(filepath, 'rb') as f:
            self.trained_models = pickle.load(f)
