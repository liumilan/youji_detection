import os
import time
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm

from .base_detector import BaseDetector, InferenceResult, DetectionLoss
from utils.metrics import Detection, nms, calculate_iou


class YOLODetector(BaseDetector):
    def __init__(
        self,
        num_classes: int = 3,
        class_names: Optional[List[str]] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        input_size: Tuple[int, int] = (640, 640),
        yolo_version: str = "v11",
        model_size: str = "n"
    ):
        super().__init__(num_classes, class_names, device, input_size)
        
        self.yolo_version = yolo_version
        self.model_size = model_size
        self.model_name = f"yolo{yolo_version}{model_size}"
        
        self.ultralytics_available = self._check_ultralytics()
        self.use_ultralytics = self.ultralytics_available
        
        self.model = None
        self.optimizer = None
        self.scheduler = None
    
    def _check_ultralytics(self) -> bool:
        try:
            import ultralytics
            return True
        except ImportError:
            return False
    
    def load_model(self, model_path: Optional[str] = None, pretrained: bool = True) -> None:
        if self.use_ultralytics and self.ultralytics_available:
            self._load_ultralytics_model(model_path, pretrained)
        else:
            self._load_custom_model(model_path, pretrained)
        
        self.is_loaded = True
    
    def _load_ultralytics_model(
        self,
        model_path: Optional[str] = None,
        pretrained: bool = True
    ) -> None:
        from ultralytics import YOLO
        
        if model_path and Path(model_path).exists():
            self.model = YOLO(model_path)
        else:
            if pretrained:
                model_name = f"yolo{self.yolo_version}{self.model_size}.pt"
            else:
                model_name = f"yolo{self.yolo_version}{self.model_size}.yaml"
            
            self.model = YOLO(model_name)
        
        self.model.to(self.device)
    
    def _load_custom_model(
        self,
        model_path: Optional[str] = None,
        pretrained: bool = True
    ) -> None:
        self.model = CustomYOLO(
            num_classes=self.num_classes,
            input_size=self.input_size,
            model_size=self.model_size
        ).to(self.device)
        
        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)
            if "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
        
        self.criterion = DetectionLoss(num_classes=self.num_classes)
    
    def train(
        self,
        train_dataloader,
        val_dataloader=None,
        epochs: int = 100,
        learning_rate: float = 1e-4,
        save_dir: str = "./checkpoints",
        experiment_name: str = "default"
    ) -> Dict[str, Any]:
        save_path = Path(save_dir) / experiment_name
        save_path.mkdir(parents=True, exist_ok=True)
        
        if self.use_ultralytics and self.ultralytics_available:
            return self._train_ultralytics(
                train_dataloader, val_dataloader, epochs, learning_rate,
                str(save_path), experiment_name
            )
        else:
            return self._train_custom(
                train_dataloader, val_dataloader, epochs, learning_rate,
                str(save_path), experiment_name
            )
    
    def _train_ultralytics(
        self,
        train_dataloader,
        val_dataloader=None,
        epochs: int = 100,
        learning_rate: float = 1e-4,
        save_dir: str = "./checkpoints",
        experiment_name: str = "default"
    ) -> Dict[str, Any]:
        data_yaml = self._create_data_yaml(train_dataloader.dataset.data_dir)
        
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=self.input_size[0],
            lr0=learning_rate,
            device=self.device,
            project=save_dir,
            name=experiment_name,
            exist_ok=True,
            patience=20,
            save=True,
            val=val_dataloader is not None,
            batch=train_dataloader.batch_size,
        )
        
        return {
            "best_model_path": str(Path(save_dir) / experiment_name / "weights" / "best.pt"),
            "last_model_path": str(Path(save_dir) / experiment_name / "weights" / "last.pt"),
            "results": results
        }
    
    def _create_data_yaml(self, data_dir: str) -> str:
        yaml_content = f"""
path: {data_dir}
train: train/images
val: val/images
test: test/images

nc: {self.num_classes}
names: {self.class_names}
"""
        yaml_path = Path(data_dir) / "dataset.yaml"
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(yaml_path, "w") as f:
            f.write(yaml_content)
        
        return str(yaml_path)
    
    def _train_custom(
        self,
        train_dataloader,
        val_dataloader=None,
        epochs: int = 100,
        learning_rate: float = 1e-4,
        save_dir: str = "./checkpoints",
        experiment_name: str = "default"
    ) -> Dict[str, Any]:
        from utils.logger import TrainingLogger
        
        logger = TrainingLogger(
            log_dir=save_dir,
            experiment_name=experiment_name
        )
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=epochs
        )
        
        best_val_map = 0.0
        best_model_path = None
        
        for epoch in range(epochs):
            self.model.train()
            train_losses = {"total": 0.0, "box": 0.0, "obj": 0.0, "cls": 0.0, "dfl": 0.0}
            
            pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in pbar:
                images = batch["images"].to(self.device)
                targets = batch["targets"]
                
                self.optimizer.zero_grad()
                
                predictions = self.model(images)
                
                loss, loss_dict = self.criterion(predictions, targets)
                
                loss.backward()
                self.optimizer.step()
                
                for key in train_losses:
                    train_losses[key] += loss_dict[key]
                
                pbar.set_postfix({"loss": f"{loss_dict['total']:.4f}"})
            
            self.scheduler.step()
            
            train_samples = len(train_dataloader)
            train_avg = {k: v / train_samples for k, v in train_losses.items()}
            
            val_map = 0.0
            val_loss = 0.0
            
            if val_dataloader:
                val_results = self._validate_custom(val_dataloader)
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
    
    def _validate_custom(self, dataloader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        
        all_detections = []
        all_ground_truths = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                images = batch["images"].to(self.device)
                targets = batch["targets"]
                
                predictions = self.model(images)
                loss, _ = self.criterion(predictions, targets)
                total_loss += loss.item()
                
                batch_detections = self._convert_predictions_to_detections(predictions, images.shape)
                all_detections.extend(batch_detections)
                
                for target in targets:
                    gts = []
                    if "boxes" in target:
                        boxes = target["boxes"]
                        labels = target["labels"]
                        for box, label in zip(boxes, labels):
                            gts.append({
                                "x1": box[0].item(),
                                "y1": box[1].item(),
                                "x2": box[2].item(),
                                "y2": box[3].item(),
                                "class_id": label.item()
                            })
                    all_ground_truths.append(gts)
        
        val_samples = len(dataloader)
        avg_loss = total_loss / val_samples
        
        return {
            "loss": avg_loss,
            "mAP": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0
        }
    
    def _convert_predictions_to_detections(
        self,
        predictions: Dict[str, torch.Tensor],
        image_shape: Tuple
    ) -> List[List[Detection]]:
        batch_detections = []
        
        boxes = predictions.get("boxes", None)
        scores = predictions.get("scores", None)
        labels = predictions.get("labels", None)
        
        if boxes is None or scores is None or labels is None:
            return [[] for _ in range(image_shape[0])]
        
        for i in range(image_shape[0]):
            image_detections = []
            for j in range(len(boxes[i])):
                box = boxes[i][j]
                score = scores[i][j].item()
                label = labels[i][j].item()
                
                detection = self._create_detection(
                    x1=box[0].item(),
                    y1=box[1].item(),
                    x2=box[2].item(),
                    y2=box[3].item(),
                    class_id=label,
                    confidence=score
                )
                image_detections.append(detection)
            
            batch_detections.append(image_detections)
        
        return batch_detections
    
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
        
        if len(image.shape) == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        
        if self.use_ultralytics and self.ultralytics_available:
            detections = self._predict_ultralytics(image, confidence_threshold, nms_threshold)
        else:
            detections = self._predict_custom(image, confidence_threshold, nms_threshold)
        
        inference_time = time.time() - start_time
        
        return detections
    
    def _predict_ultralytics(
        self,
        image: torch.Tensor,
        confidence_threshold: float,
        nms_threshold: float
    ) -> List[Detection]:
        results = self.model(
            image,
            conf=confidence_threshold,
            iou=nms_threshold,
            verbose=False
        )
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().item()
                    class_id = int(box.cls[0].cpu().item())
                    
                    detection = self._create_detection(
                        x1=float(x1), y1=float(y1),
                        x2=float(x2), y2=float(y2),
                        class_id=class_id,
                        confidence=confidence
                    )
                    detections.append(detection)
        
        return detections
    
    def _predict_custom(
        self,
        image: torch.Tensor,
        confidence_threshold: float,
        nms_threshold: float
    ) -> List[Detection]:
        self.model.eval()
        
        predictions = self.model(image)
        
        boxes = predictions.get("boxes", torch.tensor([]))
        scores = predictions.get("scores", torch.tensor([]))
        labels = predictions.get("labels", torch.tensor([]))
        
        detections = []
        
        if len(boxes.shape) > 0 and boxes.shape[0] > 0:
            for i in range(len(boxes)):
                box = boxes[i]
                score = scores[i].item() if len(scores) > i else 0.0
                label = labels[i].item() if len(labels) > i else 0
                
                if score >= confidence_threshold:
                    detection = self._create_detection(
                        x1=box[0].item(), y1=box[1].item(),
                        x2=box[2].item(), y2=box[3].item(),
                        class_id=label,
                        confidence=score
                    )
                    detections.append(detection)
        
        if nms_threshold > 0:
            detections = nms(detections, nms_threshold)
        
        return detections
    
    @torch.no_grad()
    def predict_batch(
        self,
        images: torch.Tensor,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45
    ) -> List[List[Detection]]:
        batch_detections = []
        
        for i in range(images.shape[0]):
            image = images[i:i+1]
            detections = self.predict(image, confidence_threshold, nms_threshold)
            batch_detections.append(detections)
        
        return batch_detections
    
    def save_model(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        if self.use_ultralytics and self.ultralytics_available:
            self.model.save(path)
        else:
            torch.save({
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer else None,
                "num_classes": self.num_classes,
                "class_names": self.class_names,
                "input_size": self.input_size,
                "yolo_version": self.yolo_version,
                "model_size": self.model_size
            }, path)
    
    def load_checkpoint(self, path: str) -> None:
        self.load_model(model_path=path, pretrained=False)


class CustomYOLO(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        input_size: Tuple[int, int] = (640, 640),
        model_size: str = "n"
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.input_size = input_size
        self.model_size = model_size
        
        width_multiple = {"n": 0.25, "s": 0.50, "m": 0.75, "l": 1.0, "x": 1.25}
        depth_multiple = {"n": 0.34, "s": 0.34, "m": 0.67, "l": 1.0, "x": 1.0}
        
        self.wm = width_multiple.get(model_size, 0.25)
        self.dm = depth_multiple.get(model_size, 0.34)
        
        self._build_backbone()
        self._build_neck()
        self._build_head()
    
    def _make_conv(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1) -> nn.Sequential:
        padding = (kernel_size - 1) // 2
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
    
    def _build_backbone(self):
        c1 = int(64 * self.wm)
        c2 = int(128 * self.wm)
        c3 = int(256 * self.wm)
        c4 = int(512 * self.wm)
        c5 = int(1024 * self.wm)
        
        self.stem = self._make_conv(3, c1, 3, 2)
        self.stage1 = nn.Sequential(
            self._make_conv(c1, c2, 3, 2),
            self._make_conv(c2, c2, 3, 1)
        )
        self.stage2 = nn.Sequential(
            self._make_conv(c2, c3, 3, 2),
            self._make_conv(c3, c3, 3, 1)
        )
        self.stage3 = nn.Sequential(
            self._make_conv(c3, c4, 3, 2),
            self._make_conv(c4, c4, 3, 1)
        )
        self.stage4 = nn.Sequential(
            self._make_conv(c4, c5, 3, 2),
            self._make_conv(c5, c5, 3, 1)
        )
    
    def _build_neck(self):
        c3 = int(256 * self.wm)
        c4 = int(512 * self.wm)
        c5 = int(1024 * self.wm)
        
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        
        self.conv_up1 = self._make_conv(c5, c4, 1, 1)
        self.conv_up2 = self._make_conv(c4, c3, 1, 1)
        
        self.conv_down1 = self._make_conv(c3, c4, 3, 2)
        self.conv_down2 = self._make_conv(c4, c5, 3, 2)
        
        self.conv_out3 = self._make_conv(c3, c3, 3, 1)
        self.conv_out4 = self._make_conv(c4, c4, 3, 1)
        self.conv_out5 = self._make_conv(c5, c5, 3, 1)
    
    def _build_head(self):
        c3 = int(256 * self.wm)
        c4 = int(512 * self.wm)
        c5 = int(1024 * self.wm)
        
        reg_max = 16
        
        self.reg_head = nn.ModuleList([
            nn.Conv2d(c3, 4 * reg_max, 1),
            nn.Conv2d(c4, 4 * reg_max, 1),
            nn.Conv2d(c5, 4 * reg_max, 1)
        ])
        
        self.cls_head = nn.ModuleList([
            nn.Conv2d(c3, self.num_classes, 1),
            nn.Conv2d(c4, self.num_classes, 1),
            nn.Conv2d(c5, self.num_classes, 1)
        ])
        
        self.obj_head = nn.ModuleList([
            nn.Conv2d(c3, 1, 1),
            nn.Conv2d(c4, 1, 1),
            nn.Conv2d(c5, 1, 1)
        ])
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x1 = self.stem(x)
        x2 = self.stage1(x1)
        x3 = self.stage2(x2)
        x4 = self.stage3(x3)
        x5 = self.stage4(x4)
        
        p5 = self.conv_up1(x5)
        p5_up = self.upsample(p5)
        p4 = torch.cat([p5_up, x4], dim=1)
        p4 = self.conv_up2(p4)
        p4_up = self.upsample(p4)
        p3 = torch.cat([p4_up, x3], dim=1)
        
        p3 = self.conv_out3(p3)
        p4 = self.conv_out4(p4)
        p5 = self.conv_out5(p5)
        
        features = [p3, p4, p5]
        
        all_boxes = []
        all_scores = []
        all_labels = []
        
        for i, feat in enumerate(features):
            batch_size, _, h, w = feat.shape
            
            reg_pred = self.reg_head[i](feat)
            cls_pred = self.cls_head[i](feat)
            obj_pred = self.obj_head[i](feat)
            
            cls_scores = torch.sigmoid(cls_pred)
            obj_scores = torch.sigmoid(obj_pred)
            scores = cls_scores * obj_scores
            
            for b in range(batch_size):
                max_scores, labels = torch.max(scores[b], dim=0)
                
                valid_mask = max_scores > 0.01
                if valid_mask.any():
                    valid_scores = max_scores[valid_mask]
                    valid_labels = labels[valid_mask]
                    
                    grid_y, grid_x = torch.where(valid_mask)
                    
                    stride = 8 * (2 ** i)
                    
                    boxes = []
                    for gy, gx in zip(grid_y, grid_x):
                        cx = (gx + 0.5) * stride
                        cy = (gy + 0.5) * stride
                        
                        box_size = stride * 2
                        x1 = cx - box_size / 2
                        y1 = cy - box_size / 2
                        x2 = cx + box_size / 2
                        y2 = cy + box_size / 2
                        
                        boxes.append([x1, y1, x2, y2])
                    
                    if boxes:
                        all_boxes.append(torch.tensor(boxes, dtype=torch.float32, device=x.device))
                        all_scores.append(valid_scores)
                        all_labels.append(valid_labels)
        
        result = {
            "box_loss": torch.tensor(0.0, device=x.device, requires_grad=True),
            "obj_loss": torch.tensor(0.0, device=x.device, requires_grad=True),
            "cls_loss": torch.tensor(0.0, device=x.device, requires_grad=True),
            "dfl_loss": torch.tensor(0.0, device=x.device, requires_grad=True),
        }
        
        if all_boxes:
            max_len = max(b.shape[0] for b in all_boxes)
            padded_boxes = []
            padded_scores = []
            padded_labels = []
            
            for b, s, l in zip(all_boxes, all_scores, all_labels):
                pad_len = max_len - b.shape[0]
                if pad_len > 0:
                    b = torch.cat([b, torch.zeros(pad_len, 4, device=b.device)])
                    s = torch.cat([s, torch.zeros(pad_len, device=s.device)])
                    l = torch.cat([l, torch.zeros(pad_len, device=l.device, dtype=torch.long)])
                
                padded_boxes.append(b)
                padded_scores.append(s)
                padded_labels.append(l)
            
            result["boxes"] = torch.stack(padded_boxes)
            result["scores"] = torch.stack(padded_scores)
            result["labels"] = torch.stack(padded_labels)
        
        return result
