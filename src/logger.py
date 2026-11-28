from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import mlflow
import matplotlib.pyplot as plt
import numpy as np



def mlflow_log(history,metrics, y_test, y_pred, confidences, correct_mask, class_names, low_conf_threshold=0.70):
    mlflow.log_metrics({
        "val_precision_macro": metrics["precision_macro"],
        "val_recall_macro": metrics["recall_macro"],
        "val_f1_macro": metrics["f1_macro"],
        "val_precision_weighted": metrics["precision_weighted"],
        "val_recall_weighted": metrics["recall_weighted"],
        "val_f1_weighted": metrics["f1_weighted"],
        "val_confidence_mean": metrics["confidence_mean"],
        "val_confidence_median": metrics["confidence_median"],
        "val_confidence_low_rate": metrics["confidence_low_rate"],
        "val_confidence_correct_mean": metrics["confidence_correct_mean"],
        "val_confidence_wrong_mean": metrics["confidence_wrong_mean"], 
    })

    for epoch in range(len(history.history["loss"])):
        epoch_metrics = {
            "train_loss": float(history.history["loss"][epoch]),
            "val_loss": float(history.history["val_loss"][epoch]),
        } 
        if "accuracy" in history.history:
            epoch_metrics["train_accuracy"] = float(history.history["accuracy"][epoch])
        if "val_accuracy" in history.history:
            epoch_metrics["val_accuracy"] = float(history.history["val_accuracy"][epoch])

    mlflow.log_metrics(epoch_metrics, step=epoch)


    cm_norm = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)),  normalize="true")
    fig_cm, ax_cm = plt.subplots(figsize=(12, 12))
    disp = ConfusionMatrixDisplay( confusion_matrix=np.round(cm_norm, 2), display_labels=class_names)
    disp.plot(ax=ax_cm, xticks_rotation=90, cmap="Blues", colorbar=False)
    ax_cm.set_title("Validation Confusion Matrix (Normalized)")
    plt.tight_layout()
    mlflow.log_figure(fig_cm, "confusion_matrix_normalized.png")
    plt.close(fig_cm)
        
    fig_conf, ax_conf = plt.subplots(figsize=(8, 5))
    ax_conf.hist(
    confidences[correct_mask],
    bins=20,
    range=(0, 1),
    alpha=0.7,
    label="Correct",
    )
    ax_conf.hist(
    confidences[~correct_mask],
    bins=20,
    range=(0, 1),
    alpha=0.7,
    label="Incorrect",
    )
    ax_conf.axvline(low_conf_threshold,
    color="red",  
    linestyle="--",
    label=f"Threshold ({low_conf_threshold})",
    )
    ax_conf.set_xlabel("Max Softmax Confidence")
    ax_conf.set_ylabel("Sample Count")
    ax_conf.set_title("Prediction Confidence Distribution")
    ax_conf.set_xlim(0, 1)
    ax_conf.grid(axis="y", alpha=0.3)
    ax_conf.legend()
    plt.tight_layout() 
    mlflow.log_figure(fig_conf, "confidence_distribution.png")
    plt.close(fig_conf)