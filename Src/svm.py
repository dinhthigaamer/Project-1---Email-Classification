from sklearn.svm import SVC
import evaluate
from dataset import DATASET
import pickle


class SVMModel:
    def __init__(self):
        params = {
            'C': 100,
            'kernel': 'rbf',
            'gamma': 'scale',      # chỉ áp dụng khi kernel='rbf'
            'class_weight': 'balanced'
        }
        self.model = SVC(**params)

    def train(self, X, y):
        self.model.fit(X, y)

    def test(self, X, y):
        return evaluate.evaluate(y, self.model.predict(X))
