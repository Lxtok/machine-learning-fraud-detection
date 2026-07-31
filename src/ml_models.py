'''
ml_models.py
Author: Adil Chaudhry, 32023993 

This file contains helper functions for the implementation of a LogisticRegression model
These functions are used in 02_ml_adil.ipynb
'''

# imports
import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix)
from src.config import PROCESSED_DATA, REPORTS_DIR, RANDOM_STATE

'''
Helper function load_processed() - This function loads the test and train split from the data/processed file
Uses .squeeze to reduce the dataframe to a series to ensure consistency in the data structure
'''
def load_processed():
    # load all the data/processed files
    X_train = pd.read_csv(os.path.join(PROCESSED_DATA, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DATA, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DATA, "y_train.csv")).squeeze("columns") # squeeze is used to reduce the dataframe to a series
    y_test = pd.read_csv(os.path.join(PROCESSED_DATA, "y_test.csv")).squeeze("columns")
    # return the processed files
    return X_train, X_test, y_train, y_test

'''
Helper function logistic_reg_train(X_train, y_train) - This function is the actual implementation of the machine learning (ML) logistic regression model
It has the following hyperparameters:
- class_weight: handles imbalanced dataset
- solver: optimisation algorithm
- max_iter: sets max number of iterations 
- random_state: fixed seed for random number generator
'''
def logistic_reg_train(X_train, y_train):
    # assign model and choose hyperparameters
    model = LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)
    # fit the model
    model.fit(X_train, y_train)
    return model

'''
Helper function prediction(model, X) - This function is the actual prediction from the LogisticRegression model
It produces predictions and the predicted probabilites
'''
def prediction(model, X):
    # predict class label
    y_pred = model.predict(X)
    # predict class probability and extract the probability of the positive class
    y_proba = model.predict_proba(X)[:, 1]
    # return prediciton and probability of positive class
    return y_pred, y_proba

'''
Helper function metric_eval(y_true, y_pred, y_proba) - This function prints various metrics used to evaluate the effectivness of the LogisticRegression model
It uses y_true to calculate the model's performance by comparing against y_pred 
'''
def metric_eval(y_true, y_pred, y_proba):
    # calculate metrics for model's performance
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1score = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_proba)
    avg_precision = average_precision_score(y_true, y_proba)
    cm = confusion_matrix(y_true, y_pred)

    # print metrics
    print("LogisticRegression Model Evaluation Metrics:")
    print(f"Accuracy: {accuracy:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall   : {recall:.6f}")
    print(f"F1-Score : {f1score:.6f}")
    print(f"ROC-AUC  : {roc_auc:.6f}")
    print(f"AVG-PR   : {avg_precision:.6f}")
    print("\nConfusion Matrix:")
    print (cm)

    # return metrics to save them for comparison
    return {    
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1score,
    "roc_auc": roc_auc,
    "avg_pr": avg_precision,
    "confusion_matrix": cm.tolist() # convert cm to list so it can be saved
    }

'''
Helper function save_predictions(y_true, y_pred, y_proba, filename="") - This function saves the results of the model's predictions to a csv file
Used to then compare results of Machine Learning model (ML) to Deep Learning model (DL)
Saved to "reports/"
'''
def save_predictions(y_true, y_pred, y_proba, filename="ml_logreg_prediction.csv"):
    # make the directory to save predictions
    os.makedirs(REPORTS_DIR, exist_ok=True)
    # create dataframe of actual values, predicted labels, and predicted probabilities
    pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "y_proba": y_proba}) \
      .to_csv(os.path.join(REPORTS_DIR, filename), index=False)
    # print to ensure predictions were saved appropriately 
    print(f"Saved predictions to {os.path.join(REPORTS_DIR, filename)}")