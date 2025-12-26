from sklearn.naive_bayes import GaussianNB
import evaluate
from dataset import DATASET
import pickle


class GaussianNBModel:
    def __init__(self):
        self.model = GaussianNB(var_smoothing=1e-9)

    def train(self, X, y):
        self.model.fit(X, y)

    def test(self, X, y):
        return evaluate.evaluate(y, self.model.predict(X))
