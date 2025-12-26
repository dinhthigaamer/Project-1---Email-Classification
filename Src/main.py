from logistic_regression import LogisticRegressionModel
from naive_bayes import GaussianNBModel
from random_forest import RandomForestModel
from svm import SVMModel
from sklearn.model_selection import train_test_split, StratifiedKFold
import pickle
from dataset import DATASET
import pandas as pd
from tfidf_processor import TfidfProcessor
from evaluate import evaluate
from glove_processor import GloveProcessor


def eval(y_true, y_pred):
    print(evaluate(y_true, y_pred))


# Cross-validate để chọn hyper-parameters
def cross_validate(model, X, y):
    skf = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    f1 = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        # print(f"Fold {fold}")
        # print("Train size:", len(train_idx))
        # print("Val size:", len(val_idx))
        X_train = X[train_idx]
        y_train = y.iloc[train_idx]

        X_val = X[val_idx]
        y_val = y.iloc[val_idx]

        model.train(X_train, y_train)
        f1.append(model.test(X_val, y_val)["f1"])

    print("f1 score: ", f1)
    print("average: ", sum(f1)/len(f1))


def main():
    with open(DATASET + '.pickle', 'rb') as file:
        X = pickle.load(file)

    X = pd.DataFrame(X)
    X, y = X["text"], X["label"]

    print(X)

    lr = LogisticRegressionModel()
    gnb = GaussianNBModel()
    rf = RandomForestModel()
    svm = SVMModel()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    tfidf_vectorizer = TfidfProcessor(X_train)
    # X_train_tfidf = tfidf_vectorizer.transform(X_train)
    # X_test_tfidf = tfidf_vectorizer.transform(X_test)

    glove2vec = GloveProcessor(
        glove_path="/home/pthi35/code/Hust/Prj1/Src/glove.6B.100d.txt"
    )
    X_train_vec = glove2vec.batch_to_vectors(X_train)
    X_test_vec = glove2vec.batch_to_vectors(X_test)

    models = [lr, gnb, rf, svm]
    names = ['lr', 'gnb', 'rf', 'svm']

    # cross_validate(models[0], X_train_vec, y_train)
    for i in range(len(models)):
        print(10*'-', names[i], 10*'-')

        # print("tfidf :")
        # models[i].train(X_train_tfidf, y_train)
        # print(models[i].test(X_test_tfidf, y_test))

        print("glove2vec :")
        models[i].train(X_train_vec, y_train)
        print(models[i].test(X_test_vec, y_test))


if __name__ == '__main__':
    main()
