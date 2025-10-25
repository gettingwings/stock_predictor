import xgboost as xgb
from sklearn.preprocessing import StandardScaler
import joblib
import numpy as np

class XGBClassifierWrapper:
    def __init__(self):
        self.model = None
        self.scaler = None

    def fit(self, X, y):
        self.scaler = StandardScaler()
        Xs = self.scaler.fit_transform(X)
        self.model = xgb.XGBClassifier(n_estimators=300, max_depth=5, tree_method='hist', use_label_encoder=False, eval_metric='mlogloss')
        self.model.fit(Xs, y)

    def predict(self, X):
        Xs = self.scaler.transform(X)
        return self.model.predict(Xs)

    def predict_proba(self, X):
        Xs = self.scaler.transform(X)
        return self.model.predict_proba(Xs)

    def save(self, path):
        joblib.dump({'model':self.model,'scaler':self.scaler}, path)

    def load(self, path):
        d = joblib.load(path)
        self.model = d['model']
        self.scaler = d['scaler']
