
import pandas as pd
import numpy as np
import mlflow

from sklearn.model_selection import cross_validate


def validate(model, X, y, cv=5, metrics=["f1"]):
    results = cross_validate(model, X, y, cv=cv, 
                            return_train_score=True, 
                            scoring=metrics)
   
    print("metrics:", model.__str__())
    print("")
 

    validation_results = {}
    for metric in metrics:
        validation_results[f"train_{metric}_mean"] = results[f"train_{metric}"].mean()
        validation_results[f"train_{metric}_std"] = results[f"train_{metric}"].std()
        validation_results[f"val_{metric}_mean"] =results[f"test_{metric}"].mean()
        validation_results[f"val_{metric}_std"] = results[f"test_{metric}"].std()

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