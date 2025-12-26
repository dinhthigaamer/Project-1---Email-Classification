from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, roc_auc_score


def evaluate(y_true, y_pred):
    scores = {}

    scores["acc"] = accuracy_score(y_true, y_pred)
    scores["f1"] = f1_score(y_true, y_pred)
    scores["pre"] = precision_score(y_true, y_pred)
    scores["recall"] = recall_score(y_true, y_pred)
    scores["matrix"] = confusion_matrix(y_true, y_pred)
    scores["roc_auc"] = roc_auc_score(y_true, y_pred)

    return scores
