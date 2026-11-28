from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import numpy as np



def metric_calculation(y_test, y_pred, confidences, low_conf_threshold=0.70):
    precision_macro = precision_score(
        y_test, y_pred, average="macro", zero_division=0
    )
    recall_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

    precision_weighted = precision_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    recall_weighted = recall_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    low_conf_threshold = 0.70
    mean_conf = float(np.mean(confidences))
    median_conf = float(np.median(confidences))
    low_conf_rate = float(np.mean(confidences < low_conf_threshold))
    correct_mask = y_pred == y_test
    correct_mean_conf = (
        float(np.mean(confidences[correct_mask])) if np.any(correct_mask) else 0.0
    )
    wrong_mean_conf = (
        float(np.mean(confidences[~correct_mask]))
        if np.any(~correct_mask)
        else 0.0
    )

    return {
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "confidence_mean": mean_conf,
        "confidence_median": median_conf,
        "confidence_low_rate": low_conf_rate,
        "confidence_correct_mean": correct_mean_conf,
        "confidence_wrong_mean": wrong_mean_conf,
    }
