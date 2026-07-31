'''
dl_models.py
Author: Ijan Thapa, 32018593

This file contains helper functions for the implementation of a Multi-Layer Perceptron (MLP) deep learning model
These functions are used in 03_dl_ijan.ipynb
'''

# Imports
import os
import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, average_precision_score, 
                            confusion_matrix)
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from src.config import PROCESSED_DATA, REPORTS_DIR, MODELS_DIR, RANDOM_STATE

# Set random seeds for reproducibility
np.random.seed(RANDOM_STATE)
import tensorflow as tf
tf.random.set_seed(RANDOM_STATE)

'''
Helper function load_processed() - This function loads the test and train split from the data/processed file
Uses .squeeze to reduce the dataframe to a series to ensure consistency in the data structure
'''
def load_processed():
    # load all the data/processed files
    X_train = pd.read_csv(os.path.join(PROCESSED_DATA, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DATA, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DATA, "y_train.csv")).squeeze("columns")
    y_test = pd.read_csv(os.path.join(PROCESSED_DATA, "y_test.csv")).squeeze("columns")
    # return the processed files
    return X_train, X_test, y_train, y_test

'''
Helper function build_mlp_model(input_dim, hidden_layers=[64, 32, 16]) - This function builds the MLP architecture
Parameters:
- Input_dim: number of input features (30 in credit card dataset)
- Hidden_layers: list of neurons in each hidden layer
- Dropout_rate: dropout rate for regularization to prevent overfitting
'''
def build_mlp_model(input_dim, hidden_layers=[64, 32, 16], dropout_rate=0.3):
    # Initialize Sequential model
    model = keras.Sequential()
    
    # Input layer
    model.add(layers.Input(shape=(input_dim,)))
    
    # Hidden layers with dropout for regularization
    for neurons in hidden_layers:
        model.add(layers.Dense(neurons, activation='relu'))
        model.add(layers.Dropout(dropout_rate))
    
    # Output layer (binary classification - fraud or not)
    model.add(layers.Dense(1, activation='sigmoid'))
    
    return model

'''
Helper function train_mlp_model(model, X_train, y_train, X_test, y_test, epochs=50, batch_size=128)
This function trains the MLP model with early stopping to prevent overfitting
Parameters:
- Model: the MLP model to train
- X_train, y_train: training data
- Epochs: maximum number of training epochs
- Batch_size: number of samples per gradient update
'''
def train_mlp_model(model, X_train, y_train, epochs=50, batch_size=128, validation_split=0.2):
    # Compile the model
    # Using binary_crossentropy for binary classification
    # Adam optimizer is commonly used for neural networks
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', 
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')]
    )
    
    # Set up early stopping to prevent overfitting
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    # Train the model
    history = model.fit(
        X_train, y_train,
        validation_split=validation_split,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1,
        class_weight={0: 1, 1: 100}  # handle class imbalance (fraud is rare)
    )
    
    return model, history

'''
Helper function prediction(model, X) - This function makes predictions using the trained MLP model
Returns both predicted class labels and predicted probabilities
'''
def prediction(model, X):
    # Predict class probability
    y_proba = model.predict(X, verbose=0).flatten()
    # Predict class label (threshold = 0.5)
    y_pred = (y_proba > 0.5).astype(int)
    # Return prediction and probability
    return y_pred, y_proba

'''
Helper function metric_eval(y_true, y_pred, y_proba) - This function prints various metrics 
used to evaluate the effectiveness of the MLP model
'''
def metric_eval(y_true, y_pred, y_proba):
    # Calculate metrics for model's performance
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1score = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_proba)
    avg_precision = average_precision_score(y_true, y_proba)
    cm = confusion_matrix(y_true, y_pred)

    # Print metrics
    print("MLP Deep Learning Model Evaluation Metrics:")
    print(f"Accuracy: {accuracy:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall   : {recall:.6f}")
    print(f"F1-Score : {f1score:.6f}")
    print(f"ROC-AUC  : {roc_auc:.6f}")
    print(f"AVG-PR   : {avg_precision:.6f}")
    print("\nConfusion Matrix:")
    print(cm)

    # Return metrics to save them for comparison
    return {    
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1score,
        "roc_auc": roc_auc,
        "avg_pr": avg_precision,
        "confusion_matrix": cm.tolist()
    }

'''
Helper function save_predictions(y_true, y_pred, y_proba, filename="") - This function saves 
the results of the model's predictions to a csv file
Used to compare results of Deep Learning model (DL) to Machine Learning model (ML)
Saved to "reports/"
'''
def save_predictions(y_true, y_pred, y_proba, filename="dl_mlp_predictions.csv"):
    # Make the directory to save predictions
    os.makedirs(REPORTS_DIR, exist_ok=True)
    # Create dataframe of actual values, predicted labels, and predicted probabilities
    pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "y_proba": y_proba}) \
      .to_csv(os.path.join(REPORTS_DIR, filename), index=False)
    # Print to ensure predictions were saved appropriately 
    print(f"Saved predictions to {os.path.join(REPORTS_DIR, filename)}")

'''
Helper function save_model(model, filename="mlp_model.keras") - This function saves the trained model
Saved to "models/"
'''
def save_model(model, filename="mlp_model.keras"):
    # Make the directory to save model
    os.makedirs(MODELS_DIR, exist_ok=True)
    # Save the model
    model.save(os.path.join(MODELS_DIR, filename))
    print(f"Saved model to {os.path.join(MODELS_DIR, filename)}")