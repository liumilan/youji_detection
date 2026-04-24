import os
import time
import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.rpn import AnchorGenerator
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm

from .base_detector import BaseDetector, InferenceResult, DetectionLoss
from utils.metrics import Detection, nms


class FasterRCNNDetector(BaseDetector):
    def __init__(
        self,
        num_classes: int = 3,
        class_names: Optional[List[str]] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        input_size: Tuple[int, int] = (640, 640),
        backbone: str = "resnet50",
        pretrained_backbone: bool = True
    ):
        super().__init__(num_classes, class_names, device, input_size)
        
        self.backbone_name = backbone
        self.pretrained_backbone = pretrained_backbone
        
        self.model = None
        self.optimizer = None
        self.scheduler = None
    
    def load_model(self, model_path: Optional[str] = None, pretrained: bool = True) -> None:
        self.model = self._build_faster_rcnn(pretrained=pretrained)
        self.model.to(self.device)
        
        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)
            if "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
        
        self.criterion = DetectionLoss(num_classes=self.num_classes)
        self.is_loaded = True
    
    def _build_faster_rcnn(self, pretrained: bool = True) -> FasterRCNN:
        backbone = resnet_fpn_backbone(
            backbone_name=self.backbone_name,
            weights="DEFAULT" if pretrained and self.pretrained_backbone else None,
            trainable_layers=5
        )
        
        anchor_sizes = ((32, 64, 128, 256, 512),) * 5
        aspect_ratios = ((0.5, 1.0, 2.0),) * 5
        
        anchor_generator = AnchorGenerator(
            sizes=anchor_sizes,
            aspect_ratios=aspect_ratios
        )
        
        roi_pooler = torchvision.ops.MultiScaleRoIAlign(
            featmap_names=["0", "1", "2", "3"],
            output_size=7,
            sampling_ratio=2
        )
        
        model = FasterRCNN(
            backbone=backbone,
            num_classes=self.num_classes + 1,
            rpn_anchor_generator=anchor_generator,
            box_roi_pool=roi_pooler,
            box_head=None,
            box_predictor=None,
            min_size=self.input_size[0],
            max_size=self.input_size[1] * 2,
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225],
        )
        
        return model
    
    def train(
        self,
        train_dataloader,
        val_dataloader=None,
        epochs: int = 100,
        learning_rate: float = 1e-4,
        save_dir: str = "./checkpoints",
        experiment_name: str = "default"
    ) -> Dict[str, Any]:
        from utils.logger import TrainingLogger
        
        save_path = Path(save_dir) / experiment_name
        save_path.mkdir(parents=True, exist_ok=True)
        
        logger = TrainingLogger(
            log_dir=save_dir,
            experiment_name=experiment_name
        )
        
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.SGD(
            params,
            lr=learning_rate,
            momentum=0.9,
            weight_decay=1e-4
        )
        
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=30,
            gamma=0.1
        )
        
        best_val_map = 0.0
        best_model_path = None
        
        for epoch in range(epochs):
            self.model.train()
            train_losses = {"total": 0.0, "loss_classifier": 0.0, "loss_box_reg": 0.0,
                           "loss_objectness": 0.0, "loss_rpn_box_reg": 0.0}
            
            pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in pbar:
                images = batch["images"]
                targets = batch["targets"]
                
                images = [img.to(self.device) for img in images]
                
                processed_targets = []
                for target in targets:
                    processed_target = {}
                    if "boxes" in target:
                        processed_target["boxes"] = target["boxes"].to(self.device)
                        processed_target["labels"] = target["labels"].to(self.device) + 1
                    processed_targets.append(processed_target)
                
                self.optimizer.zero_grad()
                
                loss_dict = self.model(images, processed_targets)
                
                losses = sum(loss for loss in loss_dict.values())
                
                losses.backward()
                self.optimizer.step()
                
                train_losses["total"] += losses.item()
                train_losses["loss_classifier"] += loss_dict.get("loss_classifier", torch.tensor(0.0)).item()
                train_losses["loss_box_reg"] += loss_dict.get("loss_box_reg", torch.tensor(0.0)).item()
                train_losses["loss_objectness"] += loss_dict.get("loss_objectness", torch.tensor(0.0)).item()
                train_losses["loss_rpn_box_reg"] += loss_dict.get("loss_rpn_box_reg", torch.tensor(0.0)).item()
                
                pbar.set_postfix({"loss": f"{losses.item():.4f}"})
            
            self.scheduler.step()
            
            train_samples = len(train_dataloader)
            train_avg = {k: v / train_samples for k, v in train_losses.items()}
            
            val_map = 0.0
            val_loss = 0.0
            
            if val_dataloader:
                val_results = self._validate(val_dataloader)
                val_map = val_results.get("mAP", 0.0)
                val_loss = val_results.get("loss", 0.0)
                
                if val_map > best_val_map:
                    best_val_map = val_map
                    best_model_path = Path(save_dir) / "best_model.pth"
                    self.save_model(str(best_model_path))
            
            current_lr = self.optimizer.param_groups[0]["lr"]
            
            logger.log_epoch(
                epoch=epoch + 1,
                train_loss=train_avg["total"],
                val_loss=val_loss,
                train_map=0.0,
                val_map=val_map,
                precision=val_results.get("precision", 0.0) if val_dataloader else 0.0,
                recall=val_results.get("recall", 0.0) if val_dataloader else 0.0,
                f1_score=val_results.get("f1_score", 0.0) if val_dataloader else 0.0,
                learning_rate=current_lr
            )
            
            if (epoch + 1) % 10 == 0:
                self.save_model(str(Path(save_dir) / f"model_epoch_{epoch+1}.pth"))
        
        logger.close()
        
        return {
            "best_model_path": str(best_model_path) if best_model_path else "",
            "last_model_path": str(Path(save_dir) / f"model_epoch_{epochs}.pth"),
            "best_val_map": best_val_map
        }
    
    def _validate(self, dataloader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in dataloader:
                images = batch["images"]
                targets = batch["targets"]
                
                images = [img.to(self.device) for img in images]
                
                processed_targets = []
                for target in targets:
                    processed_target = {}
                    if "boxes" in target:
                        processed_target["boxes"] = target["boxes"].to(self.device)
                        processed_target["labels"] = target["labels"].to(self.device) + 1
                    processed_targets.append(processed_target)
                
                self.model.train()
                loss_dict = self.model(images, processed_targets)
                self.model.eval()
                
                losses = sum(loss for loss in loss_dict.values())
                total_loss += losses.item()
        
        val_samples = len(dataloader)
        avg_loss = total_loss / val_samples
        
        return {
            "loss": avg_loss,
            "mAP": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0
        }
    
    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45
    ) -> List[Detection]:
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        start_time = time.time()
        
        if len(image.shape) == 4:
            image = image[0]
        
        image = image.to(self.device)
        
        self.model.eval()
        
        with torch.no_grad():
            predictions = self.model([image])
        
        detections = []
        
        if predictions and len(predictions) > 0:
            pred = predictions[0]
            boxes = pred["boxes"].cpu().numpy()
            scores = pred["scores"].cpu().numpy()
            labels = pred["labels"].cpu().numpy() - 1
            
            for box, score, label in zip(boxes, scores, labels):
                if score >= confidence_threshold:
                    label = max(0, min(label, self.num_classes - 1))
                    detection = self._create_detection(
                        x1=float(box[0]), y1=float(box[1]),
                        x2=float(box[2]), y2=float(box[3]),
                        class_id=int(label),
                        confidence=float(score)
                    )
                    detections.append(detection)
            
            if nms_threshold > 0:
                detections = nms(detections, nms_threshold)
        
        inference_time = time.time() - start_time
        
        return detections
    
    @torch.no_grad()
    def predict_batch(
        self,
        images: torch.Tensor,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45
    ) -> List[List[Detection]]:
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        self.model.eval()
        
        image_list = [images[i].to(self.device) for i in range(images.shape[0])]
        
        with torch.no_grad():
            predictions = self.model(image_list)
        
        batch_detections = []
        
        for pred in predictions:
            detections = []
            boxes = pred["boxes"].cpu().numpy()
            scores = pred["scores"].cpu().numpy()
            labels = pred["labels"].cpu().numpy() - 1
            
            for box, score, label in zip(boxes, scores, labels):
                if score >= confidence_threshold:
                    label = max(0, min(label, self.num_classes - 1))
                    detection = self._create_detection(
                        x1=float(box[0]), y1=float(box[1]),
                        x2=float(box[2]), y2=float(box[3]),
                        class_id=int(label),
                        confidence=float(score)
                    )
                    detections.append(detection)
            
            if nms_threshold > 0:
                detections = nms(detections, nms_threshold)
            
            batch_detections.append(detections)
        
        return batch_detections
    
    def save_model(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer else None,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "input_size": self.input_size,
            "backbone": self.backbone_name
        }, path)
    
    def load_checkpoint(self, path: str) -> None:
        self.load_model(model_path=path, pretrained=False)
