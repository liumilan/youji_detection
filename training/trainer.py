import os
import json
import time
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict
from tqdm import tqdm

from config import get_config
from models.detection import BaseDetector, YOLODetector, FasterRCNNDetector
from models.shadow_removal import ShadowRemovalProcessor, SimpleShadowRemover, ShadowDetector
from data import DataModule, OilLeakDataset
from utils.logger import TrainingLogger, setup_logger
from utils.metrics import Detection, GroundTruth, calculate_metrics, compute_roc_points


@dataclass
class TrainingConfig:
    epochs: int = 100
    learning_rate: float = 1e-4
    batch_size: int = 8
    weight_decay: float = 1e-4
    early_stopping_patience: int = 10
    save_best_only: bool = True
    use_shadow_removal: bool = False
    shadow_removal_method: str = "simple"


@dataclass
class ExperimentResult:
    experiment_name: str
    model_type: str
    use_shadow_removal: bool
    best_epoch: int
    best_val_map: float
    final_metrics: Dict[str, float]
    training_history: Dict[str, List[float]]
    checkpoint_path: str
    training_time: float


class TrainingEngine:
    def __init__(
        self,
        config: Optional[Dict] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.cfg = get_config()
        self.device = device
        self.config = config or {}
        
        self.logger = setup_logger("training_engine")
        self.shadow_processor = None
        self.shadow_remover = None
        self.shadow_detector = None
    
    def _setup_shadow_removal(self, method: str = "simple"):
        if method == "dsc_net":
            self.shadow_processor = ShadowRemovalProcessor(device=self.device)
        else:
            self.shadow_remover = SimpleShadowRemover(method="illumination_correction")
        
        self.shadow_detector = ShadowDetector(method="combined")
    
    def _apply_shadow_removal(
        self,
        image: torch.Tensor,
        method: str = "simple"
    ) -> torch.Tensor:
        if method == "dsc_net" and self.shadow_processor:
            return self.shadow_processor.process_batch(image)
        elif self.shadow_remover:
            image_np = image.cpu().numpy()
            image_np = np.transpose(image_np, (1, 2, 0))
            image_np = (image_np * 255).astype(np.uint8)
            
            result = self.shadow_remover.remove_shadow(image_np)
            result = result.astype(np.float32) / 255.0
            result = np.transpose(result, (2, 0, 1))
            
            return torch.from_numpy(result).to(image.device)
        
        return image
    
    def train(
        self,
        model: BaseDetector,
        datamodule: DataModule,
        training_config: TrainingConfig,
        experiment_name: Optional[str] = None,
        save_dir: Optional[str] = None
    ) -> ExperimentResult:
        start_time = time.time()
        
        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = f"exp_{timestamp}"
        
        if save_dir is None:
            save_dir = self.cfg.training.checkpoint_dir
        
        save_path = Path(save_dir) / experiment_name
        save_path.mkdir(parents=True, exist_ok=True)
        
        if training_config.use_shadow_removal:
            self._setup_shadow_removal(training_config.shadow_removal_method)
        
        train_loader = datamodule.train_dataloader()
        val_loader = datamodule.val_dataloader()
        
        training_logger = TrainingLogger(
            log_dir=self.cfg.training.log_dir,
            experiment_name=experiment_name
        )
        
        self.logger.info(f"Starting training: {experiment_name}")
        self.logger.info(f"Model: {type(model).__name__}")
        self.logger.info(f"Shadow Removal: {training_config.use_shadow_removal}")
        self.logger.info(f"Epochs: {training_config.epochs}")
        self.logger.info(f"Learning Rate: {training_config.learning_rate}")
        
        best_val_map = 0.0
        best_epoch = 0
        patience_counter = 0
        best_checkpoint_path = None
        
        for epoch in range(training_config.epochs):
            model.train_mode()
            train_loss = 0.0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{training_config.epochs}")
            
            for batch in pbar:
                images = batch["images"].to(self.device)
                
                if training_config.use_shadow_removal:
                    images = torch.stack([
                        self._apply_shadow_removal(img, training_config.shadow_removal_method)
                        for img in images
                    ])
                
                batch["images"] = images
                
                if isinstance(model, YOLODetector) and model.use_ultralytics:
                    pass
                else:
                    pass
                
                pbar.set_postfix({"status": "training"})
            
            model.eval()
            
            val_results = self._evaluate(model, val_loader, training_config)
            
            val_map = val_results.get("mAP", 0.0)
            val_loss = val_results.get("loss", 0.0)
            precision = val_results.get("precision", 0.0)
            recall = val_results.get("recall", 0.0)
            f1_score = val_results.get("f1_score", 0.0)
            
            current_lr = training_config.learning_rate
            
            training_logger.log_epoch(
                epoch=epoch + 1,
                train_loss=0.0,
                val_loss=val_loss,
                train_map=0.0,
                val_map=val_map,
                precision=precision,
                recall=recall,
                f1_score=f1_score,
                learning_rate=current_lr
            )
            
            if val_map > best_val_map:
                best_val_map = val_map
                best_epoch = epoch + 1
                patience_counter = 0
                
                best_checkpoint_path = save_path / "best_model.pth"
                model.save_model(str(best_checkpoint_path))
                
                self.logger.info(f"New best model at epoch {epoch+1} - mAP: {val_map:.4f}")
            else:
                patience_counter += 1
                
                if patience_counter >= training_config.early_stopping_patience:
                    self.logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        training_logger.close()
        
        if best_checkpoint_path:
            model.load_checkpoint(str(best_checkpoint_path))
        
        test_loader = datamodule.test_dataloader()
        final_metrics = {}
        if test_loader:
            final_metrics = self._evaluate(model, test_loader, training_config)
        
        training_time = time.time() - start_time
        
        result = ExperimentResult(
            experiment_name=experiment_name,
            model_type=type(model).__name__,
            use_shadow_removal=training_config.use_shadow_removal,
            best_epoch=best_epoch,
            best_val_map=best_val_map,
            final_metrics=final_metrics,
            training_history=training_logger.metrics_history,
            checkpoint_path=str(best_checkpoint_path) if best_checkpoint_path else "",
            training_time=training_time
        )
        
        self._save_experiment_result(result, save_path)
        
        return result
    
    def _evaluate(
        self,
        model: BaseDetector,
        dataloader,
        training_config: TrainingConfig
    ) -> Dict[str, float]:
        all_detections = []
        all_ground_truths = []
        
        dataset = dataloader.dataset if hasattr(dataloader, "dataset") else None
        
        for batch_idx, batch in enumerate(dataloader):
            images = batch["images"].to(self.device)
            image_ids = batch["image_ids"]
            
            if training_config.use_shadow_removal:
                images = torch.stack([
                    self._apply_shadow_removal(img, training_config.shadow_removal_method)
                    for img in images
                ])
            
            batch_detections = model.predict_batch(images)
            all_detections.extend(batch_detections)
            
            for i, img_id in enumerate(image_ids):
                if dataset and hasattr(dataset, "get_ground_truths"):
                    try:
                        idx = dataset.image_files.index(
                            next(p for p in dataset.image_files if p.stem == img_id)
                        )
                        gts = dataset.get_ground_truths(idx)
                    except (StopIteration, ValueError):
                        gts = []
                else:
                    gts = []
                all_ground_truths.append(gts)
        
        from utils.metrics import calculate_metrics as calc_metrics
        metrics = calc_metrics(all_detections, all_ground_truths)
        
        from utils.metrics import compute_roc_points
        fpr, tpr, _ = compute_roc_points(all_detections, all_ground_truths)
        
        metrics["roc_curve"] = {"fpr": fpr, "tpr": tpr}
        
        return metrics
    
    def _save_experiment_result(
        self,
        result: ExperimentResult,
        save_path: Path
    ):
        result_dict = asdict(result)
        result_dict["training_time_hours"] = result.training_time / 3600
        
        result_path = save_path / "experiment_result.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result_dict, f, indent=2, default=str)
        
        from utils.visualization import plot_training_curves
        plot_training_curves(
            result.training_history,
            save_path=str(save_path / "training_curves.png")
        )
        
        self.logger.info(f"Experiment result saved to: {save_path}")


class ExperimentRunner:
    def __init__(
        self,
        config: Optional[Dict] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.cfg = get_config()
        self.device = device
        self.config = config or {}
        
        self.logger = setup_logger("experiment_runner")
        self.results = {}
    
    def run_experiments(
        self,
        datamodule: DataModule,
        experiment_configs: List[Dict],
        base_save_dir: Optional[str] = None
    ) -> Dict[str, ExperimentResult]:
        if base_save_dir is None:
            base_save_dir = self.cfg.training.checkpoint_dir
        
        for exp_config in experiment_configs:
            exp_name = exp_config.get("name", f"exp_{len(self.results)}")
            model_type = exp_config.get("model_type", "yolo")
            use_shadow_removal = exp_config.get("use_shadow_removal", False)
            shadow_method = exp_config.get("shadow_method", "simple")
            
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"Starting Experiment: {exp_name}")
            self.logger.info(f"{'='*60}")
            
            model = self._create_model(model_type)
            model.load_model(pretrained=True)
            
            training_config = TrainingConfig(
                epochs=exp_config.get("epochs", self.cfg.training.epochs),
                learning_rate=exp_config.get("learning_rate", self.cfg.training.learning_rate),
                batch_size=exp_config.get("batch_size", self.cfg.dataset.batch_size),
                use_shadow_removal=use_shadow_removal,
                shadow_removal_method=shadow_method
            )
            
            engine = TrainingEngine(config=self.config, device=self.device)
            
            result = engine.train(
                model=model,
                datamodule=datamodule,
                training_config=training_config,
                experiment_name=exp_name,
                save_dir=base_save_dir
            )
            
            self.results[exp_name] = result
            
            self.logger.info(f"\nExperiment {exp_name} completed!")
            self.logger.info(f"Best mAP: {result.best_val_map:.4f} at epoch {result.best_epoch}")
            self.logger.info(f"Training time: {result.training_time:.2f} seconds")
        
        self._generate_comparison_report()
        
        return self.results
    
    def _create_model(self, model_type: str) -> BaseDetector:
        if model_type.lower() in ["yolo", "yolov10", "yolov11"]:
            version = "v11" if "v11" in model_type.lower() else "v10"
            return YOLODetector(
                num_classes=self.cfg.dataset.num_classes,
                class_names=self.cfg.dataset.classes,
                device=self.device,
                input_size=self.cfg.dataset.image_size,
                yolo_version=version,
                model_size="n"
            )
        elif model_type.lower() in ["faster_rcnn", "faster-rcnn", "rcnn"]:
            return FasterRCNNDetector(
                num_classes=self.cfg.dataset.num_classes,
                class_names=self.cfg.dataset.classes,
                device=self.device,
                input_size=self.cfg.dataset.image_size,
                backbone="resnet50"
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def _generate_comparison_report(self):
        if len(self.results) < 2:
            return
        
        comparison_dir = Path(self.cfg.evaluation.plot_dir) / "comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        
        report = {
            "summary": {},
            "experiments": {}
        }
        
        for exp_name, result in self.results.items():
            report["experiments"][exp_name] = {
                "model_type": result.model_type,
                "use_shadow_removal": result.use_shadow_removal,
                "best_epoch": result.best_epoch,
                "best_val_map": result.best_val_map,
                "training_time_seconds": result.training_time,
                "final_metrics": result.final_metrics
            }
            
            report["summary"][exp_name] = {
                "best_val_map": result.best_val_map,
                "training_time_hours": result.training_time / 3600
            }
        
        report_path = comparison_dir / "comparison_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        
        self.logger.info(f"\nComparison report generated: {report_path}")
        
        self._print_comparison_summary()
    
    def _print_comparison_summary(self):
        self.logger.info("\n" + "="*60)
        self.logger.info("EXPERIMENT COMPARISON SUMMARY")
        self.logger.info("="*60)
        
        headers = ["Experiment", "Model", "Shadow Removal", "Best mAP", "Time (h)"]
        row_format = "{:<20} {:<15} {:<18} {:<12.4f} {:<10.2f}"
        
        self.logger.info(f"{'':<20} {'':<15} {'':<18} {'':<12} {'':<10}")
        self.logger.info(f"{'Experiment':<20} {'Model':<15} {'Shadow Removal':<18} {'Best mAP':<12} {'Time (h)':<10}")
        self.logger.info("-"*60)
        
        for exp_name, result in self.results.items():
            shadow_status = "Yes" if result.use_shadow_removal else "No"
            self.logger.info(
                f"{exp_name:<20} {result.model_type:<15} {shadow_status:<18} "
                f"{result.best_val_map:<12.4f} {result.training_time/3600:<10.2f}"
            )
        
        self.logger.info("="*60)
