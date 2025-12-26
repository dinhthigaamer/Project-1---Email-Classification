from sklearn.ensemble import RandomForestClassifier
import evaluate
from dataset import DATASET
import pickle


class RandomForestModel:
    def __init__(self):
        params = {
            "n_estimators": 500,
            "max_depth": 30,
            "max_features": "sqrt",
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1
        }
        self.model = RandomForestClassifier(**params)

    def train(self, X, y):
        self.model.fit(X, y)

    def test(self, X, y):
        return evaluate.evaluate(y, self.model.predict(X))


# class ImbalanceRandomForestModel:
#     def __init__(self):
#         self.model = RandomForestClassifier(bootstrap=True, random_state=42,
#                                             class_weight='balanced_subsample')

#     def train(self, X, y):
#         self.model.fit(X, y)

#     def test(self, X, y):
#         return evaluate.evaluate(y, self.model.predict(X))
