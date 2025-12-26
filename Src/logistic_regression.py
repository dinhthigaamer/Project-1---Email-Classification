from sklearn.linear_model import LogisticRegression
import evaluate
from dataset import DATASET
import pickle


class LogisticRegressionModel:
    def __init__(self):
        params = {
            "penalty": "l2",
            "C": 10.0,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": 42
        }
        self.model = LogisticRegression(**params)

    def train(self, X, y):
        self.model.fit(X, y)

    def test(self, X, y):
        return evaluate.evaluate(y, self.model.predict(X))
