import os
import sys
import json
import base64
import io
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np
import cv2
from PIL import Image
import torch

from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_config
from models.detection import YOLODetector, FasterRCNNDetector
from models.shadow_removal import ShadowRemovalProcessor, SimpleShadowRemover, ShadowDetector
from utils.metrics import Detection
from utils.visualization import draw_boxes


class DetectionService:
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.cfg = get_config()
        
        self.models: Dict[str, Any] = {}
        self.model_paths: Dict[str, str] = {}
        
        self.shadow_processor: Optional[ShadowRemovalProcessor] = None
        self.shadow_remover: Optional[SimpleShadowRemover] = None
        self.shadow_detector: Optional[ShadowDetector] = None
        
        self._setup_shadow_detection()
    
    def _setup_shadow_detection(self):
        self.shadow_detector = ShadowDetector(method="combined")
        self.shadow_remover = SimpleShadowRemover(method="illumination_correction")
    
    def load_model(
        self,
        model_type: str,
        model_path: Optional[str] = None,
        model_name: str = "default"
    ) -> bool:
        try:
            if model_type.lower() in ["yolo", "yolov10", "yolov11"]:
                version = "v11" if "v11" in model_type.lower() else "v10"
                model = YOLODetector(
                    num_classes=self.cfg.dataset.num_classes,
                    class_names=self.cfg.dataset.classes,
                    device=self.device,
                    input_size=self.cfg.dataset.image_size,
                    yolo_version=version,
                    model_size="n"
                )
                model.load_model(model_path=model_path, pretrained=model_path is None)
            elif model_type.lower() in ["faster_rcnn", "faster-rcnn", "rcnn"]:
                model = FasterRCNNDetector(
                    num_classes=self.cfg.dataset.num_classes,
                    class_names=self.cfg.dataset.classes,
                    device=self.device,
                    input_size=self.cfg.dataset.image_size,
                    backbone="resnet50"
                )
                model.load_model(model_path=model_path, pretrained=model_path is None)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            self.models[model_name] = model
            self.model_paths[model_name] = model_path or "pretrained"
            
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        image = cv2.resize(image, self.cfg.dataset.image_size)
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        return torch.from_numpy(image).unsqueeze(0).to(self.device)
    
    def remove_shadow(
        self,
        image: np.ndarray,
        method: str = "simple"
    ) -> np.ndarray:
        if method == "simple" and self.shadow_remover:
            return self.shadow_remover.remove_shadow(image)
        elif method == "dsc_net" and self.shadow_processor:
            tensor = self.preprocess_image(image)
            result = self.shadow_processor.remove_shadow(tensor[0])
            return result
        return image
    
    def detect(
        self,
        image: np.ndarray,
        model_name: str = "default",
        use_shadow_removal: bool = False,
        shadow_method: str = "simple",
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45
    ) -> Dict[str, Any]:
        import time
        
        if model_name not in self.models:
            return {"error": f"Model '{model_name}' not loaded"}
        
        model = self.models[model_name]
        
        start_time = time.time()
        
        if use_shadow_removal:
            image = self.remove_shadow(image, shadow_method)
        
        shadow_info = {}
        if self.shadow_detector:
            shadow_result = self.shadow_detector.detect(image)
            shadow_info = {
                "shadow_percentage": shadow_result.shadow_percentage,
                "shadow_regions": shadow_result.shadow_regions
            }
        
        tensor = self.preprocess_image(image)
        
        detections = model.predict(
            tensor,
            confidence_threshold=confidence_threshold,
            nms_threshold=nms_threshold
        )
        
        inference_time = (time.time() - start_time) * 1000
        
        annotated_image = draw_boxes(
            image,
            detections,
            class_names=model.class_names
        )
        
        detections_json = [
            {
                "bbox": [float(d.x1), float(d.y1), float(d.x2), float(d.y2)],
                "class_id": d.class_id,
                "class_name": d.class_name or str(d.class_id),
                "confidence": float(d.confidence)
            }
            for d in detections
        ]
        
        return {
            "success": True,
            "inference_time_ms": inference_time,
            "num_detections": len(detections),
            "detections": detections_json,
            "shadow_info": shadow_info,
            "annotated_image": self._encode_image(annotated_image)
        }
    
    def detect_batch(
        self,
        images: List[np.ndarray],
        model_name: str = "default",
        use_shadow_removal: bool = False,
        confidence_threshold: float = 0.25
    ) -> List[Dict]:
        results = []
        for image in images:
            result = self.detect(
                image,
                model_name=model_name,
                use_shadow_removal=use_shadow_removal,
                confidence_threshold=confidence_threshold
            )
            results.append(result)
        return results
    
    def compare_models(
        self,
        image: np.ndarray,
        model_names: List[str],
        use_shadow_removal: bool = False
    ) -> Dict[str, Any]:
        results = {}
        
        for model_name in model_names:
            if model_name in self.models:
                result = self.detect(
                    image,
                    model_name=model_name,
                    use_shadow_removal=use_shadow_removal
                )
                results[model_name] = result
        
        return {
            "success": True,
            "results": results,
            "model_names": model_names
        }
    
    def get_available_models(self) -> Dict[str, Any]:
        return {
            "loaded_models": list(self.models.keys()),
            "model_info": {
                name: {
                    "type": type(self.models[name]).__name__,
                    "path": self.model_paths.get(name, "unknown"),
                    "num_classes": self.models[name].num_classes,
                    "class_names": self.models[name].class_names
                }
                for name in self.models
            }
        }
    
    def _encode_image(self, image: np.ndarray) -> str:
        if image.dtype != np.uint8:
            image = (image * 255).clip(0, 255).astype(np.uint8)
        
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        _, buffer = cv2.imencode(".jpg", image)
        return base64.b64encode(buffer).decode("utf-8")


def create_app() -> Flask:
    app = Flask(__name__, 
                static_folder="static",
                template_folder="templates")
    
    CORS(app)
    
    cfg = get_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Initializing detection service on device: {device}")
    
    detection_service = DetectionService(device=device)
    
    print("Loading default models...")
    
    try:
        default_model_type = "yolo"
        yolo_loaded = detection_service.load_model(default_model_type, model_name="yolo_default")
        if yolo_loaded:
            print("  ✅ YOLO model loaded successfully")
        else:
            print("  ⚠️ YOLO model failed to load (may need internet for first download)")
    except Exception as e:
        print(f"  ⚠️ Error loading YOLO model: {e}")
        print("  ⚠️ You can load models later via API")
    
    try:
        rcnn_loaded = detection_service.load_model("faster_rcnn", model_name="faster_rcnn_default")
        if rcnn_loaded:
            print("  ✅ Faster R-CNN model loaded successfully")
        else:
            print("  ⚠️ Faster R-CNN model failed to load (may need internet for first download)")
    except Exception as e:
        print(f"  ⚠️ Error loading Faster R-CNN model: {e}")
        print("  ⚠️ You can load models later via API")
    
    @app.route("/")
    def index():
        return render_template("index.html")
    
    @app.route("/static/<path:filename>")
    def static_files(filename):
        return send_from_directory(app.static_folder, filename)
    
    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "healthy",
            "device": device,
            "timestamp": datetime.now().isoformat()
        })
    
    @app.route("/api/models", methods=["GET"])
    def get_models():
        return jsonify(detection_service.get_available_models())
    
    @app.route("/api/models", methods=["POST"])
    def load_model():
        data = request.json
        
        model_type = data.get("model_type", "yolo")
        model_path = data.get("model_path")
        model_name = data.get("model_name", "default")
        
        success = detection_service.load_model(
            model_type=model_type,
            model_path=model_path,
            model_name=model_name
        )
        
        if success:
            return jsonify({
                "success": True,
                "message": f"Model '{model_name}' loaded successfully"
            })
        else:
            return jsonify({
                "success": False,
                "message": f"Failed to load model '{model_name}'"
            }), 500
    
    @app.route("/api/detect", methods=["POST"])
    def detect():
        if "image" not in request.files and "image" not in request.json:
            return jsonify({"error": "No image provided"}), 400
        
        if "image" in request.files:
            file = request.files["image"]
            image_bytes = file.read()
            image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_data = request.json.get("image")
            if image_data.startswith("data:image"):
                image_data = image_data.split(",")[1]
            image_bytes = base64.b64decode(image_data)
            image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        model_name = request.form.get("model_name", "yolo_default") if request.form else \
                     request.json.get("model_name", "yolo_default")
        
        use_shadow_removal = request.form.get("use_shadow_removal", "false").lower() == "true" if request.form else \
                            request.json.get("use_shadow_removal", False)
        
        shadow_method = request.form.get("shadow_method", "simple") if request.form else \
                       request.json.get("shadow_method", "simple")
        
        confidence_threshold = float(request.form.get("confidence_threshold", 0.25)) if request.form else \
                              float(request.json.get("confidence_threshold", 0.25))
        
        nms_threshold = float(request.form.get("nms_threshold", 0.45)) if request.form else \
                       float(request.json.get("nms_threshold", 0.45))
        
        result = detection_service.detect(
            image=image,
            model_name=model_name,
            use_shadow_removal=use_shadow_removal,
            shadow_method=shadow_method,
            confidence_threshold=confidence_threshold,
            nms_threshold=nms_threshold
        )
        
        return jsonify(result)
    
    @app.route("/api/compare", methods=["POST"])
    def compare():
        if "image" not in request.files and "image" not in request.json:
            return jsonify({"error": "No image provided"}), 400
        
        if "image" in request.files:
            file = request.files["image"]
            image_bytes = file.read()
            image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_data = request.json.get("image")
            if image_data.startswith("data:image"):
                image_data = image_data.split(",")[1]
            image_bytes = base64.b64decode(image_data)
            image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        model_names = request.form.getlist("model_names") if request.form else \
                     request.json.get("model_names", ["yolo_default", "faster_rcnn_default"])
        
        use_shadow_removal = request.form.get("use_shadow_removal", "false").lower() == "true" if request.form else \
                            request.json.get("use_shadow_removal", False)
        
        result = detection_service.compare_models(
            image=image,
            model_names=model_names,
            use_shadow_removal=use_shadow_removal
        )
        
        return jsonify(result)
    
    @app.route("/api/config", methods=["GET"])
    def get_api_config():
        return jsonify({
            "dataset": {
                "num_classes": cfg.dataset.num_classes,
                "classes": cfg.dataset.classes,
                "image_size": cfg.dataset.image_size
            },
            "model": {
                "input_size": cfg.model.input_size,
                "confidence_threshold": cfg.model.confidence_threshold,
                "nms_threshold": cfg.model.nms_threshold
            },
            "api": {
                "supported_formats": cfg.api.supported_formats,
                "max_upload_size": cfg.api.max_upload_size
            }
        })
    
    return app


if __name__ == "__main__":
    app = create_app()
    
    cfg = get_config()
    app.run(
        host=cfg.api.host,
        port=cfg.api.port,
        debug=cfg.api.debug
    )
