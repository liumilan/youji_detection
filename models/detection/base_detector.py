import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from utils.metrics import Detection, GroundTruth


@dataclass
class InferenceResult:
    detections: List[Detection]
    inference_time: float
    image_size: Tuple[int, int]


class BaseDetector(ABC):
    def __init__(
        self,
        num_classes: int = 3,
        class_names: Optional[List[str]] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        input_size: Tuple[int, int] = (640, 640)
    ):
        self.num_classes = num_classes
        self.class_names = class_names or ["no_leak", "pipe_leak", "ground_leak"]
        self.device = device
        self.input_size = input_size
        self.model = None
        self.is_loaded = False
    
    @abstractmethod
    def load_model(self, model_path: Optional[str] = None, pretrained: bool = True) -> None:
        pass
    
    @abstractmethod
    def train(
        self,
        train_dataloader,
        val_dataloader=None,
        epochs: int = 100,
        learning_rate: float = 1e-4,
        save_dir: str = "./checkpoints",
        experiment_name: str = "default"
    ) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45
    ) -> List[Detection]:
        pass
    
    @abstractmethod
    @torch.no_grad()
    def predict_batch(
        self,
        images: torch.Tensor,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45
    ) -> List[List[Detection]]:
        pass
    
    @abstractmethod
    def save_model(self, path: str) -> None:
        pass
    
    @abstractmethod
    def load_checkpoint(self, path: str) -> None:
        pass
    
    def to(self, device: str):
        self.device = device
        if self.model:
            self.model = self.model.to(device)
        return self
    
    def eval(self):
        if self.model:
            self.model.eval()
        return self
    
    def train_mode(self):
        if self.model:
            self.model.train()
        return self
    
    def _create_detection(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        class_id: int,
        confidence: float
    ) -> Detection:
        class_name = self.class_names[class_id] if class_id < len(self.class_names) else str(class_id)
        return Detection(
            x1=x1, y1=y1, x2=x2, y2=y2,
            class_id=class_id,
            confidence=confidence,
            class_name=class_name
        )


class DetectionLoss(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        lambda_box: float = 7.5,
        lambda_obj: float = 1.0,
        lambda_cls: float = 0.5,
        lambda_dfl: float = 1.5
    ):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_box = lambda_box
        self.lambda_obj = lambda_obj
        self.lambda_cls = lambda_cls
        self.lambda_dfl = lambda_dfl
        
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        box_loss = predictions.get("box_loss", torch.tensor(0.0))
        obj_loss = predictions.get("obj_loss", torch.tensor(0.0))
        cls_loss = predictions.get("cls_loss", torch.tensor(0.0))
        dfl_loss = predictions.get("dfl_loss", torch.tensor(0.0))
        
        total_loss = (
            self.lambda_box * box_loss +
            self.lambda_obj * obj_loss +
            self.lambda_cls * cls_loss +
            self.lambda_dfl * dfl_loss
        )
        
        loss_dict = {
            "total": total_loss.item(),
            "box": box_loss.item() if isinstance(box_loss, torch.Tensor) else box_loss,
            "obj": obj_loss.item() if isinstance(obj_loss, torch.Tensor) else obj_loss,
            "cls": cls_loss.item() if isinstance(cls_loss, torch.Tensor) else cls_loss,
            "dfl": dfl_loss.item() if isinstance(dfl_loss, torch.Tensor) else dfl_loss,
        }
        
        return total_loss, loss_dict
