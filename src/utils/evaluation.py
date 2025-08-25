
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score

from sklearn.model_selection import cross_validate

def cross_validation(model, X, y, cv=5, random_state=42, print_log=True):
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    metrics = {}
    X = np.array(X)
    y = np.array(y)
    k = 1

    metrics["train_accuracy"] = np.array([])
    metrics["test_accuracy"] = np.array([])

    metrics["train_recall"] = np.array([])
    metrics["test_recall"] = np.array([])

    metrics["train_precision"] = np.array([])
    metrics["test_precision"] = np.array([])

    metrics["train_f1"] = np.array([])
    metrics["test_f1"] = np.array([])

    for train_index, test_index in skf.split(X, y):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        if print_log:
            print(f"n_fold: {k}")
            #print(f"TRAIN indices: {train_index}, TEST indices: {test_index}")
            print(f"y_train class counts: {np.bincount(y_train)}")
            print(f"y_test class counts: {np.bincount(y_test)}\n")
        
        model.fit(X_train, y_train)
        y_train_predict = model.predict(X_train)
        y_test_predict = model.predict(X_test)

        metrics["train_accuracy"] = np.append(metrics["train_accuracy"], accuracy_score(y_train, y_train_predict))
        metrics["test_accuracy"] = np.append(metrics["test_accuracy"], accuracy_score(y_test, y_test_predict))

        metrics["train_recall"] = np.append(metrics["train_recall"],recall_score(y_train, y_train_predict))
        metrics["test_recall"] = np.append(metrics["test_recall"], recall_score(y_test, y_test_predict))

        metrics["train_precision"] = np.append(metrics["train_precision"], precision_score(y_train, y_train_predict))
        metrics["test_precision"] = np.append(metrics["test_precision"], precision_score(y_test, y_test_predict))

        metrics["train_f1"] = np.append(metrics["train_f1"], f1_score(y_train, y_train_predict))
        metrics["test_f1"] = np.append(metrics["test_f1"], f1_score(y_test, y_test_predict))
        k += 1
    return metrics


def validate(model, X, y, cv=5, metrics=["f1"], print_log=True):
    results = cross_validation(model, X, y, cv=cv)
    if print_log:
        print("metrics:", model.__str__())
        print("")
 

    validation_results = {}
    for metric in metrics:
        validation_results[f"train_{metric}_mean"] = results[f"train_{metric}"].mean()
        validation_results[f"train_{metric}_std"] = results[f"train_{metric}"].std()
        validation_results[f"val_{metric}_mean"] =results[f"test_{metric}"].mean()
        validation_results[f"val_{metric}_std"] = results[f"test_{metric}"].std()

        if print_log:
            print("{} train: {} +- {}".format(metric, validation_results[f"train_{metric}_mean"], validation_results[f"train_{metric}_std"]))
            print("{} test: {} +- {}".format(metric, validation_results[f"val_{metric}_mean"], validation_results[f"val_{metric}_std"]))
            print("")

    return validation_results



def feature_importance_reg_log(model, X, y):
    model.fit(X, y)
    sorted_indices_ascending = np.argsort(np.abs(model.coef_[0]))
    sorted_indices_descending = np.flip(sorted_indices_ascending)
    coefficients = model.coef_[0][sorted_indices_descending]   
    
    feature_importance = coefficients
    feature_names = X.columns[sorted_indices_descending] 
    importance_df = pd.DataFrame({
        "feature_name": feature_names,
        "coef": feature_importance
    })
    return importance_df