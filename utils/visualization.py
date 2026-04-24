import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from .metrics import Detection, GroundTruth


def draw_boxes(
    image: np.ndarray,
    detections: List[Detection],
    ground_truths: Optional[List[GroundTruth]] = None,
    class_names: Optional[List[str]] = None,
    colors: Optional[Dict[int, Tuple[int, int, int]]] = None,
    show_confidence: bool = True,
    thickness: int = 2
) -> np.ndarray:
    img = image.copy()
    
    if colors is None:
        colors = {
            0: (0, 255, 0),
            1: (255, 0, 0),
            2: (0, 0, 255),
            3: (255, 255, 0),
            4: (255, 0, 255),
        }
    
    if ground_truths:
        for gt in ground_truths:
            color = colors.get(gt.class_id, (0, 255, 0))
            x1, y1, x2, y2 = int(gt.x1), int(gt.y1), int(gt.x2), int(gt.y2)
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            
            label = class_names[gt.class_id] if class_names and gt.class_id < len(class_names) else str(gt.class_id)
            cv2.putText(img, f"GT: {label}", (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    for det in detections:
        color = colors.get(det.class_id, (255, 0, 0))
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        
        label = class_names[det.class_id] if class_names and det.class_id < len(class_names) else str(det.class_id)
        if show_confidence:
            text = f"{label}: {det.confidence:.2f}"
        else:
            text = label
        
        cv2.putText(img, text, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return img


def plot_training_curves(
    history: Dict,
    save_path: Optional[str] = None,
    show: bool = False
) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    epochs = history.get("epochs", [])
    
    ax = axes[0, 0]
    if "train_loss" in history and "val_loss" in history:
        ax.plot(epochs, history["train_loss"], "b-", label="Train Loss")
        ax.plot(epochs, history["val_loss"], "r-", label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training and Validation Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    if "train_map" in history and "val_map" in history:
        ax.plot(epochs, history["train_map"], "b-", label="Train mAP")
        ax.plot(epochs, history["val_map"], "r-", label="Val mAP")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("mAP")
        ax.set_title("Training and Validation mAP")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    ax = axes[1, 0]
    if "precision" in history and "recall" in history:
        ax.plot(epochs, history["precision"], "g-", label="Precision")
        ax.plot(epochs, history["recall"], "m-", label="Recall")
        ax.plot(epochs, history.get("f1_score", []), "c-", label="F1 Score")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Metric Value")
        ax.set_title("Precision, Recall, F1 Score")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    if "learning_rate" in history:
        ax.plot(epochs, history["learning_rate"], "k-")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate Schedule")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    if show:
        plt.show()
    
    return fig


def plot_pr_curve(
    precisions: List[float],
    recalls: List[float],
    f1_scores: Optional[List[float]] = None,
    save_path: Optional[str] = None,
    title: str = "Precision-Recall Curve",
    show: bool = False
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 8))
    
    ax.plot(recalls, precisions, "b-", linewidth=2)
    ax.fill_between(recalls, precisions, alpha=0.3)
    
    if f1_scores:
        best_idx = np.argmax(f1_scores)
        if best_idx < len(recalls) and best_idx < len(precisions):
            ax.scatter([recalls[best_idx]], [precisions[best_idx]], 
                      c="r", s=100, zorder=5, label=f"Best F1: {f1_scores[best_idx]:.3f}")
    
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    if show:
        plt.show()
    
    return fig


def plot_roc_curve(
    fpr: List[float],
    tpr: List[float],
    auc_value: Optional[float] = None,
    save_path: Optional[str] = None,
    title: str = "ROC Curve",
    show: bool = False
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 8))
    
    ax.plot(fpr, tpr, "b-", linewidth=2)
    ax.fill_between(fpr, tpr, alpha=0.3)
    
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Chance")
    
    if auc_value is not None:
        ax.plot([], [], " ", label=f"AUC = {auc_value:.4f}")
    
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    if show:
        plt.show()
    
    return fig


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    title: str = "Confusion Matrix",
    normalize: bool = True,
    show: bool = False
) -> plt.Figure:
    import seaborn as sns
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    if normalize:
        row_sums = confusion_matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_norm = confusion_matrix.astype(float) / row_sums
        fmt = ".2f"
        data = cm_norm
    else:
        fmt = "d"
        data = confusion_matrix
    
    sns.heatmap(
        data,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={"label": "Normalized Count" if normalize else "Count"}
    )
    
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    if show:
        plt.show()
    
    return fig


def save_detections(
    image: np.ndarray,
    detections: List[Detection],
    ground_truths: Optional[List[GroundTruth]] = None,
    class_names: Optional[List[str]] = None,
    save_path: str = None,
    show: bool = False
) -> np.ndarray:
    result_img = draw_boxes(image, detections, ground_truths, class_names)
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(save_path, cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR))
    
    if show:
        plt.figure(figsize=(12, 8))
        plt.imshow(result_img)
        plt.axis("off")
        plt.show()
    
    return result_img


def compare_models_plot(
    model_results: Dict[str, Dict],
    save_path: Optional[str] = None,
    show: bool = False
) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    models = list(model_results.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
    
    ax = axes[0, 0]
    metrics_map = ["AP@0.5", "AP@0.75", "mAP"]
    x = np.arange(len(metrics_map))
    width = 0.25
    
    for i, (model_name, results) in enumerate(model_results.items()):
        values = [results.get(m, 0) for m in metrics_map]
        ax.bar(x + i * width, values, width, label=model_name, color=colors[i])
    
    ax.set_xlabel("Metric")
    ax.set_ylabel("Value")
    ax.set_title("Detection Metrics Comparison")
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(metrics_map)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    for i, (model_name, results) in enumerate(model_results.items()):
        pr_curve = results.get("pr_curve", {})
        recalls = pr_curve.get("recalls", [])
        precisions = pr_curve.get("precisions", [])
        if recalls and precisions:
            ax.plot(recalls, precisions, label=f"{model_name}", color=colors[i], linewidth=2)
    
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PR Curve Comparison")
    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 0]
    for i, (model_name, results) in enumerate(model_results.items()):
        roc_curve = results.get("roc_curve", {})
        fpr = roc_curve.get("fpr", [])
        tpr = roc_curve.get("tpr", [])
        if fpr and tpr:
            ax.plot(fpr, tpr, label=f"{model_name}", color=colors[i], linewidth=2)
    
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    metrics_compare = ["best_precision", "best_recall", "best_f1_score"]
    x = np.arange(len(metrics_compare))
    width = 0.25
    
    metric_labels = ["Precision", "Recall", "F1 Score"]
    
    for i, (model_name, results) in enumerate(model_results.items()):
        values = [results.get(m, 0) for m in metrics_compare]
        ax.bar(x + i * width, values, width, label=model_name, color=colors[i])
    
    ax.set_xlabel("Metric")
    ax.set_ylabel("Value")
    ax.set_title("Performance Metrics")
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(metric_labels)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    if show:
        plt.show()
    
    return fig
