import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import pandas as pd

def plot_correlation_heatmap(data):
    """
    Plot a correlation heatmap for the given data.
    
    Args:
        data (pandas.DataFrame): The input data.
    """
    try:
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(data.corr(numeric_only=True), annot=True, cmap='coolwarm', ax=ax)
        plt.title('Correlation Heatmap', fontsize=16)
        plt.tight_layout()
        fig.savefig("correlation_heatmap.png")
        plt.show()

    except Exception as e:
        print("Error while plotting correlation heatmap:", e)


def plot_admission_scatter(data):
    """
    Plot GRE score vs TOEFL score colored by Admit_Chance.
    
    Args:
        data (pandas.DataFrame): The input data.
    """
    try:
        fig, ax = plt.subplots(figsize=(12, 7))
        sns.scatterplot(
            x='GRE_Score',
            y='TOEFL_Score',
            data=data,
            hue='Admit_Chance',
            ax=ax
        )
        plt.title('GRE Score vs TOEFL Score')
        plt.tight_layout()
        fig.savefig("admission_scatter.png")
        plt.show()

    except Exception as e:
        print("Error while plotting admission scatter:", e)


def plot_feature_distributions(X_train, X_train_scaled):
    """
    Plot feature distributions before and after scaling
    for GRE_Score and TOEFL_Score.
    
    Args:
        X_train (pandas.DataFrame): Original training features.
        X_train_scaled (numpy.ndarray): Scaled training features.
    """
    try:
        scaled_df = pd.DataFrame(X_train_scaled, columns=X_train.columns)

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        sns.histplot(X_train['GRE_Score'], kde=True, ax=axes[0, 0])
        axes[0, 0].set_title("GRE_Score (Original)")

        sns.histplot(scaled_df['GRE_Score'], kde=True, ax=axes[0, 1])
        axes[0, 1].set_title("GRE_Score (Scaled)")

        sns.histplot(X_train['TOEFL_Score'], kde=True, ax=axes[1, 0])
        axes[1, 0].set_title("TOEFL_Score (Original)")

        sns.histplot(scaled_df['TOEFL_Score'], kde=True, ax=axes[1, 1])
        axes[1, 1].set_title("TOEFL_Score (Scaled)")

        plt.tight_layout()
        fig.savefig("feature_distributions.png")
        plt.show()

    except Exception as e:
        print("Error while plotting feature distributions:", e)


def plot_loss_curve(model):
    """
    Plot the loss curve of the trained neural network model.
    
    Args:
        model: Trained MLPClassifier model.
    """
    try:
        fig, ax = plt.subplots(figsize=(10, 6))
        plt.plot(model.loss_curve_, color='blue', label='Loss')
        plt.title("Loss Curve")
        plt.xlabel("Iterations")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        fig.savefig("loss_curve.png")
        plt.show()

    except Exception as e:
        print("Error while plotting loss curve:", e)


def plot_confusion_matrix(y_true, y_pred, classes, normalize=False, title='Confusion Matrix'):
    """
    Plot the confusion matrix for the given true and predicted labels.
    
    Args:
        y_true (numpy.ndarray): Array of true labels.
        y_pred (numpy.ndarray): Array of predicted labels.
        classes (list): List of class labels.
        normalize (bool, optional): Whether to normalize the confusion matrix. Default is False.
        title (str, optional): Title for the plot. Default is 'Confusion Matrix'.
    """
    try:
        cm = confusion_matrix(y_true, y_pred)

        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, cmap='Blues', xticklabels=classes, yticklabels=classes, ax=ax)
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        plt.title(title, fontsize=16)
        plt.tight_layout()
        fig.savefig("confusion_matrix.png")
        plt.show()

    except Exception as e:
        print("Error while plotting confusion matrix:", e)