import os
import sys
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional


_loggers = {}


def setup_logger(
    name: str = "oil_leak_detection",
    log_dir: Optional[str] = None,
    level: int = logging.INFO,
    console: bool = True,
    file: bool = True
) -> logging.Logger:
    global _loggers
    
    if name in _loggers:
        return _loggers[name]
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    if file and log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")
        
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    _loggers[name] = logger
    return logger


def get_logger(name: str = "oil_leak_detection") -> logging.Logger:
    if name not in _loggers:
        return setup_logger(name, console=True, file=False)
    return _loggers[name]


class TrainingLogger:
    def __init__(self, log_dir: str, experiment_name: str = "default"):
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = setup_logger(
            name=f"training_{experiment_name}",
            log_dir=str(self.log_dir),
            console=True,
            file=True
        )
        
        self.metrics_history = {
            "train_loss": [],
            "val_loss": [],
            "train_map": [],
            "val_map": [],
            "precision": [],
            "recall": [],
            "f1_score": [],
            "learning_rate": [],
            "epochs": []
        }
        
        self._tensorboard_writer = None
    
    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_map: float,
        val_map: float,
        precision: float,
        recall: float,
        f1_score: float,
        learning_rate: float
    ):
        self.metrics_history["epochs"].append(epoch)
        self.metrics_history["train_loss"].append(train_loss)
        self.metrics_history["val_loss"].append(val_loss)
        self.metrics_history["train_map"].append(train_map)
        self.metrics_history["val_map"].append(val_map)
        self.metrics_history["precision"].append(precision)
        self.metrics_history["recall"].append(recall)
        self.metrics_history["f1_score"].append(f1_score)
        self.metrics_history["learning_rate"].append(learning_rate)
        
        self.logger.info(
            f"Epoch {epoch:3d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train mAP: {train_map:.4f} | "
            f"Val mAP: {val_map:.4f} | "
            f"P: {precision:.4f} | R: {recall:.4f} | F1: {f1_score:.4f}"
        )
        
        self._log_to_tensorboard(
            epoch, train_loss, val_loss, train_map, val_map,
            precision, recall, f1_score, learning_rate
        )
    
    def _log_to_tensorboard(
        self, epoch, train_loss, val_loss, train_map, val_map,
        precision, recall, f1_score, learning_rate
    ):
        try:
            from torch.utils.tensorboard import SummaryWriter
            
            if self._tensorboard_writer is None:
                tb_dir = self.log_dir / "tensorboard"
                self._tensorboard_writer = SummaryWriter(log_dir=str(tb_dir))
            
            self._tensorboard_writer.add_scalar("Loss/Train", train_loss, epoch)
            self._tensorboard_writer.add_scalar("Loss/Val", val_loss, epoch)
            self._tensorboard_writer.add_scalar("mAP/Train", train_map, epoch)
            self._tensorboard_writer.add_scalar("mAP/Val", val_map, epoch)
            self._tensorboard_writer.add_scalar("Metrics/Precision", precision, epoch)
            self._tensorboard_writer.add_scalar("Metrics/Recall", recall, epoch)
            self._tensorboard_writer.add_scalar("Metrics/F1", f1_score, epoch)
            self._tensorboard_writer.add_scalar("LR", learning_rate, epoch)
            
        except ImportError:
            pass
    
    def log_message(self, message: str, level: str = "info"):
        if level == "debug":
            self.logger.debug(message)
        elif level == "warning":
            self.logger.warning(message)
        elif level == "error":
            self.logger.error(message)
        else:
            self.logger.info(message)
    
    def save_history(self, filename: str = "training_history.json"):
        import json
        
        history_file = self.log_dir / filename
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(self.metrics_history, f, indent=2)
        
        self.logger.info(f"Training history saved to: {history_file}")
    
    def close(self):
        if self._tensorboard_writer:
            self._tensorboard_writer.close()
        self.save_history()
