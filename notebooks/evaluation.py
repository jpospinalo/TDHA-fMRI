
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate


def validate(model, X, y, cv=5, metrics=["f1"]):
    results = cross_validate(model, X, y, cv=cv, 
                            return_train_score=True, 
                            scoring=metrics)
    metric = metrics[0]
    print("metrics:", model.__str__())
    print("")
    for metric in metrics:
        print("{} train: {} +- {}".format(metric, results[f"train_{metric}"].mean(), results[f"train_{metric}"].std()))
        print("{} test: {} +- {}".format(metric, results[f"test_{metric}"].mean(), results[f"test_{metric}"].std()))
        print("")

    return results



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