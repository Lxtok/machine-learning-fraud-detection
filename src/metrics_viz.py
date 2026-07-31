# Fraud detection model evaluation metrics visualisation
# Testing and visualising outputs


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


from pathlib import Path


from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)


# evaluating the possible predictions
def evaluate_fraud_predictions(actual_outcomes, model_outputs):
    predictions = (model_outputs >= 0.5).astype(int)


    # Confusion Matrix
    confusem = confusion_matrix(actual_outcomes, predictions)
    print("Confusion Matrix:")
    print(confusem)


    # plotting the matrix
    plt.figure(figsize=(5, 4))
    sns.heatmap(confusem, annot=True, fmt='d', cmap='Blues')
    plt.title("Confusion Matrix at a 0.5 threshold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()


    # Classifc report
    print("\nClassification Report:")
    print(classification_report(actual_outcomes, predictions))




# wrapper function to handle ROC and PR plotting
def plot_roc_and_pr(actual_outcomes, model_outputs):
    # ROC Curve
    # using probs from model to get ROC values
    false_positive_rate, true_positive_rate, _ = roc_curve(actual_outcomes, model_outputs)
    area_under_curve = roc_auc_score(actual_outcomes, model_outputs)


    # then plotting the ROC curve
    plt.figure()
    plt.plot(false_positive_rate, true_positive_rate, label=f"AUC = {area_under_curve:.2f}")
    plt.plot([0, 1], [0, 1], linestyle='--', color='grey')  # Diagonal line as that allows random guessing
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.show()


    # Precision-Recall Curve
    precision_values, recall_values, _ = precision_recall_curve(actual_outcomes, model_outputs)
    average_precision = average_precision_score(actual_outcomes, model_outputs)


    # plotting it
    plt.figure()
    plt.plot(recall_values, precision_values, label=f"Average Precision = {average_precision:.2f}")
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision (how correct our 1s are)")
    plt.legend()
    plt.show()  # visualising it




# manually trying some thresholds (can change values if needed)
def try_thresholds(actual_outcomes, fraud_scores):
    thresholds = [0.2, 0.4, 0.5, 0.6, 0.8]
    all_results = []


    for value in thresholds:
        guesses = (fraud_scores >= value).astype(int)


        true_positives = ((actual_outcomes == 1) & (guesses == 1)).sum()
        false_positives = ((actual_outcomes == 0) & (guesses == 1)).sum()
        false_negatives = ((actual_outcomes == 1) & (guesses == 0)).sum()


        if true_positives + false_positives > 0:
            precision = true_positives / (true_positives + false_positives)
        else:
            precision = 0  # no positive predictions


        if true_positives + false_negatives > 0:
            recall = true_positives / (true_positives + false_negatives)
        else:
            recall = 0  # no actual positives


        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0  #if its 0 then theres no point, its meaningless


        all_results.append({
            "threshold": value,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3)
        })


    print("\nmanual threshold results:")
    for row in all_results:
        print(row)


    return pd.DataFrame(all_results)




# then we compare the multiple models, by using pr curves
def compare_models_pr(actual_outcomes, model_prediction_probabilities):

    plt.figure(figsize=(7, 5))
    for model_name, prediction_scores in model_prediction_probabilities.items():
        precision, recall, _ = precision_recall_curve(actual_outcomes, prediction_scores)
        avg_precision = average_precision_score(actual_outcomes, prediction_scores)
        plt.plot(recall, precision, label=f"{model_name} (AP = {avg_precision:.2f})")


    plt.title("Comparing Models (PR curves)")
    plt.xlabel("How many actual positives we caught (Recall)")
    plt.ylabel("Precision")
    plt.legend()
    plt.show()
