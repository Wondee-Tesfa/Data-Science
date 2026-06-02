import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score, recall_score

def evaluate_classification_model(model, X_test, y_test, model_name="Model"):
    """
    Comprehensive evaluation of a classification model.
    """
    if isinstance(model, torch.nn.Module):
        model.eval()
        with torch.no_grad():
            y_prob = model(torch.FloatTensor(X_test.values)).numpy().flatten()
            y_pred = (y_prob >= 0.5).astype(int)
    else:
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    print(f"--- {model_name} Evaluation ---")
    print(classification_report(y_test, y_pred))

    if y_prob is not None:
        auc = roc_auc_score(y_test, y_prob)
        print(f"ROC-AUC Score: {auc:.4f}")

    return {
        "report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_prob) if y_prob is not None else None
    }

def compare_models(models_dict, X_test, y_test):
    """
    Compares multiple models and returns a summary DataFrame (Task 3.4).
    """
    results = []
    for name, model in models_dict.items():
        if isinstance(model, torch.nn.Module):
            model.eval()
            with torch.no_grad():
                y_prob = model(torch.FloatTensor(X_test.values)).numpy().flatten()
                y_pred = (y_prob >= 0.5).astype(int)
        else:
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob) if y_prob is not None else "N/A"
        })
    return pd.DataFrame(results)

def analyze_errors(model, X_test, y_test):
    """
    Identifies False Positives and False Negatives for error analysis (Task 3.4).
    """
    if isinstance(model, torch.nn.Module):
        y_pred = (model(torch.FloatTensor(X_test.values)).detach().numpy() >= 0.5).astype(int).flatten()
    else:
        y_pred = model.predict(X_test)
    
    error_df = X_test.copy()
    error_df['actual'] = y_test
    error_df['predicted'] = y_pred
    
    false_negatives = error_df[(error_df['actual'] == 1) & (error_df['predicted'] == 0)]
    false_positives = error_df[(error_df['actual'] == 0) & (error_df['predicted'] == 1)]
    
    return {
        "false_negatives": false_negatives,
        "false_positives": false_positives
    }

def plot_confusion_matrix(cm, classes, title='Confusion Matrix'):
    """
    Plots the confusion matrix using Seaborn.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.show()

def plot_roc_curve(y_test, y_prob, model_name="Model"):
    """
    Plots the ROC curve.
    """
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc_score(y_test, y_prob):.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.show()