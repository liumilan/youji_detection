import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class DatasetConfig:
    name: str = "oil_leak_detection"
    image_size: tuple = (640, 640)
    num_classes: int = 3
    classes: List[str] = field(default_factory=lambda: ["no_leak", "pipe_leak", "ground_leak"])
    
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    batch_size: int = 8
    num_workers: int = 4
    
    data_dir: str = "data/dataset"
    train_dir: str = "data/dataset/train"
    val_dir: str = "data/dataset/val"
    test_dir: str = "data/dataset/test"
    
    synthetic_data: Dict[str, Any] = field(default_factory=lambda: {
        "num_images": 1000,
        "background_variations": 50,
        "leak_types": ["pipe", "ground"],
        "augmentations": True
    })


@dataclass
class ModelConfig:
    yolo_version: str = "v11"
    yolo_model_size: str = "n"
    
    faster_rcnn_backbone: str = "resnet50"
    faster_rcnn_pretrained: bool = True
    
    input_size: tuple = (640, 640)
    confidence_threshold: float = 0.25
    nms_threshold: float = 0.45


@dataclass
class TrainingConfig:
    epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    
    optimizer: str = "AdamW"
    scheduler: str = "cosine"
    
    early_stopping_patience: int = 10
    save_best_only: bool = True
    
    log_dir: str = "outputs/logs"
    checkpoint_dir: str = "outputs/checkpoints"
    
    device: str = "cuda"
    mixed_precision: bool = True


@dataclass
class EvaluationConfig:
    iou_thresholds: List[float] = field(default_factory=lambda: [0.5, 0.75])
    pr_curve_iou: float = 0.5
    roc_curve_iou: float = 0.5
    
    metrics: List[str] = field(default_factory=lambda: [
        "mAP", "precision", "recall", "f1_score",
        "confusion_matrix", "pr_curve", "roc_curve"
    ])
    
    result_dir: str = "outputs/results"
    plot_dir: str = "outputs/plots"


@dataclass
class ShadowRemovalConfig:
    model_name: str = "DSC-Net"
    input_size: tuple = (256, 256)
    pretrained: bool = True
    
    enable_shadow_removal: bool = True
    shadow_detection_threshold: float = 0.3


@dataclass
class APIConfig:
    host: str = "0.0.0.0"
    port: int = 5000
    debug: bool = False
    
    upload_dir: str = "uploads"
    max_upload_size: int = 16 * 1024 * 1024
    
    supported_formats: List[str] = field(default_factory=lambda: [
        "jpg", "jpeg", "png", "bmp"
    ])


@dataclass
class Config:
    project_root: str = field(default_factory=lambda: str(Path(__file__).parent.parent.parent))
    
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    shadow_removal: ShadowRemovalConfig = field(default_factory=ShadowRemovalConfig)
    api: APIConfig = field(default_factory=APIConfig)
    
    def __post_init__(self):
        self._resolve_paths()
    
    def _resolve_paths(self):
        root = Path(self.project_root)
        
        self.dataset.data_dir = str(root / self.dataset.data_dir)
        self.dataset.train_dir = str(root / self.dataset.train_dir)
        self.dataset.val_dir = str(root / self.dataset.val_dir)
        self.dataset.test_dir = str(root / self.dataset.test_dir)
        
        self.training.log_dir = str(root / self.training.log_dir)
        self.training.checkpoint_dir = str(root / self.training.checkpoint_dir)
        
        self.evaluation.result_dir = str(root / self.evaluation.result_dir)
        self.evaluation.plot_dir = str(root / self.evaluation.plot_dir)
        
        self.api.upload_dir = str(root / self.api.upload_dir)
    
    def create_directories(self):
        dirs_to_create = [
            self.dataset.data_dir,
            self.dataset.train_dir,
            self.dataset.val_dir,
            self.dataset.test_dir,
            self.training.log_dir,
            self.training.checkpoint_dir,
            self.evaluation.result_dir,
            self.evaluation.plot_dir,
            self.api.upload_dir,
        ]
        
        for dir_path in dirs_to_create:
            Path(dir_path).mkdir(parents=True, exist_ok=True)


_config_instance = None


def get_config() -> Config:
    global _config_instance
    if _config_instance is None:
        _config_instance = Config()
        _config_instance.create_directories()
    return _config_instance
