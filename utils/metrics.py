import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    confidence: float
    class_name: Optional[str] = None


@dataclass
class GroundTruth:
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: Optional[str] = None


def calculate_iou(box1: Tuple[float, float, float, float], 
                  box2: Tuple[float, float, float, float]) -> float:
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    x1_inter = max(x1_1, x1_2)
    y1_inter = max(y1_1, y1_2)
    x2_inter = min(x2_1, x2_2)
    y2_inter = min(y2_1, y2_2)
    
    if x2_inter <= x1_inter or y2_inter <= y1_inter:
        return 0.0
    
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    
    union_area = area1 + area2 - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def nms(detections: List[Detection], iou_threshold: float = 0.45) -> List[Detection]:
    if len(detections) == 0:
        return []
    
    detections = sorted(detections, key=lambda x: x.confidence, reverse=True)
    
    keep = []
    indices = list(range(len(detections)))
    
    while indices:
        current_idx = indices[0]
        keep.append(detections[current_idx])
        
        remaining = []
        for idx in indices[1:]:
            iou = calculate_iou(
                (detections[current_idx].x1, detections[current_idx].y1,
                 detections[current_idx].x2, detections[current_idx].y2),
                (detections[idx].x1, detections[idx].y1,
                 detections[idx].x2, detections[idx].y2)
            )
            if iou <= iou_threshold:
                remaining.append(idx)
        
        indices = remaining
    
    return keep


def match_detections(
    detections: List[Detection],
    ground_truths: List[GroundTruth],
    iou_threshold: float = 0.5
) -> Tuple[List[bool], List[bool], List[float]]:
    detected = [False] * len(detections)
    matched = [False] * len(ground_truths)
    ious = [0.0] * len(detections)
    
    for det_idx, det in enumerate(detections):
        best_iou = 0.0
        best_gt_idx = -1
        
        for gt_idx, gt in enumerate(ground_truths):
            if matched[gt_idx] or det.class_id != gt.class_id:
                continue
            
            iou = calculate_iou(
                (det.x1, det.y1, det.x2, det.y2),
                (gt.x1, gt.y1, gt.x2, gt.y2)
            )
            
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        ious[det_idx] = best_iou
        if best_iou >= iou_threshold and best_gt_idx >= 0:
            detected[det_idx] = True
            matched[best_gt_idx] = True
    
    return detected, matched, ious


def calculate_precision_recall(
    all_detections: List[List[Detection]],
    all_ground_truths: List[List[GroundTruth]],
    iou_threshold: float = 0.5,
    confidence_thresholds: Optional[List[float]] = None
) -> Tuple[List[float], List[float], List[float]]:
    if confidence_thresholds is None:
        confidence_thresholds = np.linspace(0.0, 1.0, 101).tolist()
    
    precisions = []
    recalls = []
    f1_scores = []
    
    all_det_confs = []
    all_det_labels = []
    all_gt_labels = []
    
    total_gt = 0
    for image_dets, image_gts in zip(all_detections, all_ground_truths):
        total_gt += len(image_gts)
        
        detected, matched, _ = match_detections(image_dets, image_gts, iou_threshold)
        
        for det, is_detected in zip(image_dets, detected):
            all_det_confs.append(det.confidence)
            all_det_labels.append(1 if is_detected else 0)
        
        all_gt_labels.extend([1] * len(image_gts))
    
    if total_gt == 0:
        return [0.0], [0.0], [0.0]
    
    sorted_indices = np.argsort(all_det_confs)[::-1]
    sorted_confs = [all_det_confs[i] for i in sorted_indices]
    sorted_labels = [all_det_labels[i] for i in sorted_indices]
    
    for conf_thresh in confidence_thresholds:
        tp = 0
        fp = 0
        
        for conf, label in zip(sorted_confs, sorted_labels):
            if conf >= conf_thresh:
                if label == 1:
                    tp += 1
                else:
                    fp += 1
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / total_gt if total_gt > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
    
    return precisions, recalls, f1_scores


def calculate_map(
    all_detections: List[List[Detection]],
    all_ground_truths: List[List[GroundTruth]],
    iou_thresholds: List[float]
) -> Dict[str, float]:
    results = {}
    
    for iou_thresh in iou_thresholds:
        precisions, recalls, _ = calculate_precision_recall(
            all_detections, all_ground_truths, iou_thresh
        )
        
        sorted_recalls_indices = np.argsort(recalls)
        sorted_recalls = [recalls[i] for i in sorted_recalls_indices]
        sorted_precisions = [precisions[i] for i in sorted_recalls_indices]
        
        ap = 0.0
        for i in range(1, len(sorted_recalls)):
            width = sorted_recalls[i] - sorted_recalls[i-1]
            height = max(sorted_precisions[i], sorted_precisions[i-1])
            ap += width * height
        
        results[f"AP@{iou_thresh}"] = ap
    
    if 0.5 in iou_thresholds:
        results["AP@0.5"] = results.get("AP@0.5", 0.0)
    if 0.75 in iou_thresholds:
        results["AP@0.75"] = results.get("AP@0.75", 0.0)
    
    if len(iou_thresholds) > 1:
        results["mAP"] = sum(results.values()) / len(results)
    
    return results


def calculate_metrics(
    all_detections: List[List[Detection]],
    all_ground_truths: List[List[GroundTruth]],
    iou_thresholds: List[float] = None,
    pr_iou: float = 0.5
) -> Dict:
    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.75]
    
    metrics = {}
    
    map_results = calculate_map(all_detections, all_ground_truths, iou_thresholds)
    metrics.update(map_results)
    
    precisions, recalls, f1_scores = calculate_precision_recall(
        all_detections, all_ground_truths, pr_iou
    )
    
    best_f1_idx = np.argmax(f1_scores)
    metrics["best_precision"] = precisions[best_f1_idx]
    metrics["best_recall"] = recalls[best_f1_idx]
    metrics["best_f1_score"] = f1_scores[best_f1_idx]
    
    metrics["pr_curve"] = {
        "precisions": precisions,
        "recalls": recalls,
        "f1_scores": f1_scores
    }
    
    return metrics


def compute_roc_points(
    all_detections: List[List[Detection]],
    all_ground_truths: List[List[GroundTruth]],
    iou_threshold: float = 0.5
) -> Tuple[List[float], List[float], List[float]]:
    all_scores = []
    all_labels = []
    
    for image_dets, image_gts in zip(all_detections, all_ground_truths):
        detected, matched, _ = match_detections(image_dets, image_gts, iou_threshold)
        
        for det, is_detected in zip(image_dets, detected):
            all_scores.append(det.confidence)
            all_labels.append(1 if is_detected else 0)
        
        for is_matched in matched:
            if not is_matched:
                all_scores.append(0.0)
                all_labels.append(1)
    
    if len(set(all_labels)) < 2:
        return [0.0, 1.0], [0.0, 1.0], [0.5]
    
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
    
    return fpr.tolist(), tpr.tolist(), thresholds.tolist()
