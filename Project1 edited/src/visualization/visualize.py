import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve, classification_report
import pandas as pd
import os

def plot_confusion_matrix(y_true, y_pred, output_path=None):
    """
    Plot and optionally save confusion matrix.

    Parameters:
    y_true (array): True labels
    y_pred (array): Predicted labels
    output_path (str): Path to save the plot (optional)
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    
    fig = plt.gcf()
    plt.show()
    return fig

def plot_roc_curve(y_true, y_probs, output_path=None):
    """
    Plot and optionally save ROC curve.

    Parameters:
    y_true (array): True labels
    y_probs (array): Predicted probabilities for positive class
    output_path (str): Path to save the plot (optional)
    """
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    
    fig = plt.gcf()
    plt.show()
    return fig

def plot_precision_recall_curve(y_true, y_probs, output_path=None):
    """
    Plot and optionally save Precision-Recall curve.

    Parameters:
    y_true (array): True labels
    y_probs (array): Predicted probabilities for positive class
    output_path (str): Path to save the plot (optional)
    """
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    
    fig = plt.gcf()
    plt.show()
    return fig

def plot_feature_importance(model, feature_names, output_path=None, top_n=10):
    """
    Plot feature importance for tree-based models.

    Parameters:
    model: Trained model with feature_importances_
    feature_names (list): List of feature names
    output_path (str): Path to save the plot (optional)
    top_n (int): Number of top features to show
    """
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        feat_importance = pd.DataFrame({'feature': feature_names, 'importance': importance})
        feat_importance = feat_importance.sort_values('importance', ascending=False).head(top_n)

        plt.figure(figsize=(10, 6))
        sns.barplot(x='importance', y='feature', data=feat_importance)
        plt.title(f'Top {top_n} Feature Importance')
        plt.tight_layout()
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        
        fig = plt.gcf()
        plt.show()
        return fig
    else:
        print("Model does not have feature_importances_ attribute")

def plot_missing_values(df, output_path=None):
    """
    Visualizes missing value patterns to satisfy EDA Task 3.1.
    """
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap='viridis')
    plt.title('Missing Value Patterns')
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    return plt.gcf()

def plot_correlation_matrix(df, output_path=None):
    """
    Plot correlation matrix heatmap.

    Parameters:
    df (pd.DataFrame): Dataframe with numerical features
    output_path (str): Path to save the plot (optional)
    """
    plt.figure(figsize=(12, 10))
    corr = df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', square=True)
    plt.title('Correlation Matrix')
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    
    fig = plt.gcf()
    plt.show()
    return fig

def plot_distribution(df, column, output_path=None):
    """
    Plot distribution of a numerical column.

    Parameters:
    df (pd.DataFrame): Dataframe
    column (str): Column name
    output_path (str): Path to save the plot (optional)
    """
    plt.figure(figsize=(8, 6))
    sns.histplot(df[column], kde=True)
    plt.title(f'Distribution of {column}')
    plt.xlabel(column)
    plt.ylabel('Frequency')
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    
    fig = plt.gcf()
    plt.show()
    return fig

def save_classification_report(y_true, y_pred, output_path):
    """
    Save classification report to a text file.

    Parameters:
    y_true (array): True labels
    y_pred (array): Predicted labels
    output_path (str): Path to save the report
    """
    report = classification_report(y_true, y_pred)
    with open(output_path, 'w') as f:
        f.write(report)
    try:
        display_path = os.path.relpath(output_path)
    except Exception:
        display_path = output_path
    print(f"Classification report saved to {display_path}")