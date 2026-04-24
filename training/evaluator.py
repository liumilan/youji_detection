import os
import json
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict
from tqdm import tqdm

from config import get_config
from models.detection import BaseDetector
from models.shadow_removal import ShadowRemovalProcessor, SimpleShadowRemover
from data import OilLeakDataset
from utils.metrics import (
    Detection, GroundTruth,
    calculate_metrics, compute_roc_points,
    calculate_iou, match_detections
)
from utils.visualization import (
    plot_pr_curve, plot_roc_curve,
    plot_confusion_matrix, compare_models_plot,
    save_detections
)


@dataclass
class EvaluationResult:
    model_name: str
    use_shadow_removal: bool
    ap_05: float
    ap_075: float
    map: float
    precision: float
    recall: float
    f1_score: float
    pr_curve: Dict[str, List[float]]
    roc_curve: Dict[str, List[float]]
    confusion_matrix: Optional[np.ndarray]
    sample_detections: List[Dict]
    inference_time_ms: float


class ModelEvaluator:
    def __init__(
        self,
        config: Optional[Dict] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.cfg = get_config()
        self.device = device
        self.config = config or {}
        
        self.shadow_processor = None
        self.shadow_remover = None
    
    def _setup_shadow_removal(self, method: str = "simple"):
        if method == "dsc_net":
            self.shadow_processor = ShadowRemovalProcessor(device=self.device)
        else:
            self.shadow_remover = SimpleShadowRemover(method="illumination_correction")
    
    def _apply_shadow_removal(
        self,
        image: torch.Tensor,
        method: str = "simple"
    ) -> torch.Tensor:
        if method == "dsc_net" and self.shadow_processor:
            return self.shadow_processor.process_batch(image.unsqueeze(0))[0]
        elif self.shadow_remover:
            image_np = image.cpu().numpy()
            image_np = np.transpose(image_np, (1, 2, 0))
            image_np = (image_np * 255).astype(np.uint8)
            
            result = self.shadow_remover.remove_shadow(image_np)
            result = result.astype(np.float32) / 255.0
            result = np.transpose(result, (2, 0, 1))
            
            return torch.from_numpy(result).to(image.device)
        
        return image
    
    def evaluate(
        self,
        model: BaseDetector,
        dataset: OilLeakDataset,
        use_shadow_removal: bool = False,
        shadow_method: str = "simple",
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        save_results: bool = True,
        output_dir: Optional[str] = None,
        model_name: str = "model"
    ) -> EvaluationResult:
        if output_dir is None:
            output_dir = self.cfg.evaluation.result_dir
        
        output_path = Path(output_dir) / model_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        if use_shadow_removal:
            self._setup_shadow_removal(shadow_method)
        
        all_detections: List[List[Detection]] = []
        all_ground_truths: List[List[GroundTruth]] = []
        
        sample_detections = []
        
        import time
        total_inference_time = 0.0
        
        model.eval()
        
        for idx in tqdm(range(len(dataset)), desc=f"Evaluating {model_name}"):
            item = dataset[idx]
            image = item["image"].to(self.device)
            image_id = item["image_id"]
            
            ground_truths = dataset.get_ground_truths(idx)
            all_ground_truths.append(ground_truths)
            
            start_time = time.time()
            
            if use_shadow_removal:
                image = self._apply_shadow_removal(image, shadow_method)
            
            detections = model.predict(
                image.unsqueeze(0),
                confidence_threshold=confidence_threshold,
                nms_threshold=nms_threshold
            )
            
            inference_time = (time.time() - start_time) * 1000
            total_inference_time += inference_time
            
            all_detections.append(detections)
            
            if idx < 10:
                original_image = self._get_original_image(item["image_path"])
                if original_image is not None:
                    sample_path = output_path / f"sample_{idx:03d}.jpg"
                    annotated = save_detections(
                        original_image,
                        detections,
                        ground_truths,
                        class_names=model.class_names,
                        save_path=str(sample_path)
                    )
                    
                    sample_detections.append({
                        "image_id": image_id,
                        "image_path": str(sample_path),
                        "num_detections": len(detections),
                        "num_ground_truths": len(ground_truths),
                        "detections": [
                            {
                                "bbox": [d.x1, d.y1, d.x2, d.y2],
                                "class_id": d.class_id,
                                "class_name": d.class_name,
                                "confidence": d.confidence
                            }
                            for d in detections
                        ]
                    })
        
        avg_inference_time = total_inference_time / len(dataset)
        
        metrics = calculate_metrics(
            all_detections,
            all_ground_truths,
            iou_thresholds=self.cfg.evaluation.iou_thresholds,
            pr_iou=self.cfg.evaluation.pr_curve_iou
        )
        
        fpr, tpr, _ = compute_roc_points(
            all_detections,
            all_ground_truths,
            iou_threshold=self.cfg.evaluation.roc_curve_iou
        )
        
        confusion_matrix = self._compute_confusion_matrix(
            all_detections,
            all_ground_truths,
            num_classes=model.num_classes
        )
        
        result = EvaluationResult(
            model_name=model_name,
            use_shadow_removal=use_shadow_removal,
            ap_05=metrics.get("AP@0.5", 0.0),
            ap_075=metrics.get("AP@0.75", 0.0),
            map=metrics.get("mAP", 0.0),
            precision=metrics.get("best_precision", 0.0),
            recall=metrics.get("best_recall", 0.0),
            f1_score=metrics.get("best_f1_score", 0.0),
            pr_curve=metrics.get("pr_curve", {"precisions": [], "recalls": [], "f1_scores": []}),
            roc_curve={"fpr": fpr, "tpr": tpr},
            confusion_matrix=confusion_matrix,
            sample_detections=sample_detections,
            inference_time_ms=avg_inference_time
        )
        
        if save_results:
            self._save_evaluation_results(result, output_path, model.class_names)
        
        return result
    
    def _get_original_image(self, image_path: str) -> Optional[np.ndarray]:
        try:
            import cv2
            image = cv2.imread(image_path)
            if image is not None:
                return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception:
            pass
        return None
    
    def _compute_confusion_matrix(
        self,
        all_detections: List[List[Detection]],
        all_ground_truths: List[List[GroundTruth]],
        num_classes: int,
        iou_threshold: float = 0.5
    ) -> np.ndarray:
        confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
        
        for detections, ground_truths in zip(all_detections, all_ground_truths):
            detected, matched, _ = match_detections(detections, ground_truths, iou_threshold)
            
            for det, is_detected in zip(detections, detected):
                if is_detected:
                    for gt in ground_truths:
                        if gt.class_id == det.class_id:
                            iou = calculate_iou(
                                (det.x1, det.y1, det.x2, det.y2),
                                (gt.x1, gt.y1, gt.x2, gt.y2)
                            )
                            if iou >= iou_threshold:
                                confusion_matrix[gt.class_id, det.class_id] += 1
                                break
                else:
                    if det.class_id < num_classes:
                        false_pos_class = det.class_id
                        confusion_matrix[num_classes - 1 if num_classes > 1 else 0, false_pos_class] += 1
            
            for gt in ground_truths:
                is_matched = any(
                    det.class_id == gt.class_id and
                    calculate_iou(
                        (det.x1, det.y1, det.x2, det.y2),
                        (gt.x1, gt.y1, gt.x2, gt.y2)
                    ) >= iou_threshold
                    for det in detections
                )
                if not is_matched and gt.class_id < num_classes:
                    confusion_matrix[gt.class_id, num_classes - 1 if num_classes > 1 else 0] += 1
        
        return confusion_matrix
    
    def _save_evaluation_results(
        self,
        result: EvaluationResult,
        output_path: Path,
        class_names: List[str]
    ):
        result_dict = asdict(result)
        result_dict["confusion_matrix"] = result.confusion_matrix.tolist()
        
        result_path = output_path / "evaluation_result.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result_dict, f, indent=2, default=str)
        
        if result.pr_curve and len(result.pr_curve["precisions"]) > 0:
            plot_pr_curve(
                precisions=result.pr_curve["precisions"],
                recalls=result.pr_curve["recalls"],
                f1_scores=result.pr_curve.get("f1_scores"),
                save_path=str(output_path / "pr_curve.png"),
                title=f"PR Curve - {result.model_name}"
            )
        
        if result.roc_curve and len(result.roc_curve["fpr"]) > 0:
            from sklearn.metrics import auc
            try:
                auc_value = auc(result.roc_curve["fpr"], result.roc_curve["tpr"])
            except Exception:
                auc_value = None
            
            plot_roc_curve(
                fpr=result.roc_curve["fpr"],
                tpr=result.roc_curve["tpr"],
                auc_value=auc_value,
                save_path=str(output_path / "roc_curve.png"),
                title=f"ROC Curve - {result.model_name}"
            )
        
        if result.confusion_matrix is not None and len(class_names) > 0:
            plot_confusion_matrix(
                confusion_matrix=result.confusion_matrix,
                class_names=class_names,
                save_path=str(output_path / "confusion_matrix.png"),
                title=f"Confusion Matrix - {result.model_name}"
            )


class ComparisonEvaluator:
    def __init__(
        self,
        config: Optional[Dict] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.cfg = get_config()
        self.device = device
        self.config = config or {}
        
        self.results: Dict[str, EvaluationResult] = {}
    
    def add_result(self, name: str, result: EvaluationResult):
        self.results[name] = result
    
    def compare(
        self,
        output_dir: Optional[str] = None,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        if output_dir is None:
            output_dir = self.cfg.evaluation.plot_dir
        
        output_path = Path(output_dir) / "comparison"
        output_path.mkdir(parents=True, exist_ok=True)
        
        comparison = {
            "models": list(self.results.keys()),
            "metrics": {},
            "inference_times": {}
        }
        
        for name, result in self.results.items():
            comparison["metrics"][name] = {
                "AP@0.5": result.ap_05,
                "AP@0.75": result.ap_075,
                "mAP": result.map,
                "precision": result.precision,
                "recall": result.recall,
                "f1_score": result.f1_score
            }
            comparison["inference_times"][name] = result.inference_time_ms
        
        model_results = {}
        for name, result in self.results.items():
            model_results[name] = {
                "AP@0.5": result.ap_05,
                "AP@0.75": result.ap_075,
                "mAP": result.map,
                "best_precision": result.precision,
                "best_recall": result.recall,
                "best_f1_score": result.f1_score,
                "pr_curve": result.pr_curve,
                "roc_curve": result.roc_curve
            }
        
        if len(model_results) > 1:
            compare_models_plot(
                model_results=model_results,
                save_path=str(output_path / "model_comparison.png")
            )
        
        comparison_path = output_path / "comparison_report.json"
        with open(comparison_path, "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2, default=str)
        
        self._print_comparison_table()
        
        return comparison
    
    def _print_comparison_table(self):
        print("\n" + "="*80)
        print("MODEL COMPARISON")
        print("="*80)
        
        headers = ["Model", "AP@0.5", "AP@0.75", "mAP", "Precision", "Recall", "F1", "Inference (ms)"]
        print(f"\n{'':<25} {'':<10} {'':<10} {'':<10} {'':<10} {'':<10} {'':<10} {'':<15}")
        print(f"{'Model':<25} {'AP@0.5':<10} {'AP@0.75':<10} {'mAP':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Inference (ms)':<15}")
        print("-"*80)
        
        for name, result in self.results.items():
            print(
                f"{name:<25} "
                f"{result.ap_05:<10.4f} "
                f"{result.ap_075:<10.4f} "
                f"{result.map:<10.4f} "
                f"{result.precision:<10.4f} "
                f"{result.recall:<10.4f} "
                f"{result.f1_score:<10.4f} "
                f"{result.inference_time_ms:<15.2f}"
            )
        
        print("="*80)
