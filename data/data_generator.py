import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, asdict
import random
from tqdm import tqdm


@dataclass
class LeakRegion:
    x: int
    y: int
    width: int
    height: int
    leak_type: str
    class_id: int


class SyntheticOilLeakGenerator:
    def __init__(
        self,
        output_dir: str,
        image_size: Tuple[int, int] = (640, 640),
        num_images: int = 1000,
        random_seed: int = 42
    ):
        self.output_dir = Path(output_dir)
        self.image_size = image_size
        self.num_images = num_images
        self.random_seed = random_seed
        
        np.random.seed(random_seed)
        random.seed(random_seed)
        
        self.images_dir = self.output_dir / "images"
        self.annotations_dir = self.output_dir / "annotations"
        
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)
        
        self.class_mapping = {
            "no_leak": 0,
            "pipe_leak": 1,
            "ground_leak": 2
        }
        
        self.class_names = ["no_leak", "pipe_leak", "ground_leak"]
    
    def generate_background(self) -> np.ndarray:
        h, w = self.image_size
        
        bg_type = np.random.choice(["concrete", "metal", "mixed", "dark"])
        
        if bg_type == "concrete":
            base_color = np.random.randint(100, 140, 3)
            image = np.full((h, w, 3), base_color, dtype=np.uint8)
            noise = np.random.randint(-15, 15, (h, w, 3))
            image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            for _ in range(np.random.randint(5, 15)):
                x1 = np.random.randint(0, w)
                y1 = np.random.randint(0, h)
                x2 = x1 + np.random.randint(50, 200)
                y2 = y1 + np.random.randint(2, 8)
                cv2.line(image, (x1, y1), (x2, y2), 
                        tuple(np.random.randint(80, 120, 3).tolist()), 
                        thickness=np.random.randint(1, 3))
        
        elif bg_type == "metal":
            base_color = np.random.randint(140, 180, 3)
            image = np.full((h, w, 3), base_color, dtype=np.uint8)
            
            for i in range(h):
                if np.random.random() < 0.3:
                    image[i, :] = np.clip(
                        image[i, :].astype(np.int16) + np.random.randint(-10, 10),
                        0, 255
                    ).astype(np.uint8)
            
            for _ in range(np.random.randint(3, 8)):
                x = np.random.randint(0, w)
                y = np.random.randint(0, h)
                r = np.random.randint(3, 15)
                cv2.circle(image, (x, y), r, 
                          tuple(np.random.randint(100, 140, 3).tolist()), -1)
        
        elif bg_type == "dark":
            base_color = np.random.randint(40, 80, 3)
            image = np.full((h, w, 3), base_color, dtype=np.uint8)
            noise = np.random.randint(-10, 10, (h, w, 3))
            image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        else:
            image = np.zeros((h, w, 3), dtype=np.uint8)
            
            num_areas = np.random.randint(3, 6)
            for _ in range(num_areas):
                pts = []
                for _ in range(np.random.randint(3, 6)):
                    pts.append([np.random.randint(0, w), np.random.randint(0, h)])
                pts = np.array(pts, np.int32)
                pts = pts.reshape((-1, 1, 2))
                
                color = np.random.randint(50, 180, 3)
                cv2.fillPoly(image, [pts], tuple(color.tolist()))
            
            noise = np.random.randint(-10, 10, (h, w, 3))
            image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return image
    
    def add_shadow(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        
        shadow_type = np.random.choice(["irregular", "linear", "corner"])
        
        if shadow_type == "irregular":
            num_shadows = np.random.randint(1, 3)
            for _ in range(num_shadows):
                center_x = np.random.randint(w // 4, 3 * w // 4)
                center_y = np.random.randint(h // 4, 3 * h // 4)
                
                mask = np.zeros((h, w), dtype=np.float32)
                
                for _ in range(np.random.randint(5, 15)):
                    x = np.random.randint(max(0, center_x - 100), min(w, center_x + 100))
                    y = np.random.randint(max(0, center_y - 100), min(h, center_y + 100))
                    radius = np.random.randint(30, 80)
                    cv2.circle(mask, (x, y), radius, 1.0, -1)
                
                mask = cv2.GaussianBlur(mask, (21, 21), 0)
                
                intensity = np.random.uniform(0.3, 0.7)
                for c in range(3):
                    image[:, :, c] = np.clip(
                        image[:, :, c].astype(np.float32) * (1 - intensity * mask),
                        0, 255
                    ).astype(np.uint8)
        
        elif shadow_type == "linear":
            y_start = np.random.randint(0, h // 2)
            height = np.random.randint(h // 4, h // 2)
            
            gradient = np.linspace(0, 1, height)
            if np.random.random() > 0.5:
                gradient = gradient[::-1]
            
            intensity = np.random.uniform(0.3, 0.6)
            for y in range(height):
                shadow_val = gradient[y] * intensity
                for c in range(3):
                    image[y_start + y, :, c] = np.clip(
                        image[y_start + y, :, c].astype(np.float32) * (1 - shadow_val),
                        0, 255
                    ).astype(np.uint8)
        
        else:
            corner = np.random.choice(["top_left", "top_right", "bottom_left", "bottom_right"])
            intensity = np.random.uniform(0.3, 0.6)
            
            y_coords, x_coords = np.mgrid[0:h, 0:w]
            
            if corner == "top_left":
                dist = np.sqrt(x_coords ** 2 + y_coords ** 2)
            elif corner == "top_right":
                dist = np.sqrt((w - x_coords) ** 2 + y_coords ** 2)
            elif corner == "bottom_left":
                dist = np.sqrt(x_coords ** 2 + (h - y_coords) ** 2)
            else:
                dist = np.sqrt((w - x_coords) ** 2 + (h - y_coords) ** 2)
            
            max_dist = np.sqrt(w ** 2 + h ** 2)
            shadow_mask = 1 - (dist / max_dist)
            shadow_mask = np.clip(shadow_mask, 0, 1)
            
            for c in range(3):
                image[:, :, c] = np.clip(
                    image[:, :, c].astype(np.float32) * (1 - intensity * shadow_mask),
                    0, 255
                ).astype(np.uint8)
        
        return image
    
    def generate_pipe_leak(
        self,
        image: np.ndarray
    ) -> Tuple[np.ndarray, LeakRegion]:
        h, w = image.shape[:2]
        
        pipe_width = np.random.randint(40, 80)
        pipe_y = np.random.randint(h // 4, 3 * h // 4)
        
        pipe_color = np.random.randint(100, 160, 3)
        pipe_image = image.copy()
        
        cv2.rectangle(
            pipe_image,
            (0, pipe_y - pipe_width // 2),
            (w, pipe_y + pipe_width // 2),
            tuple(pipe_color.tolist()),
            -1
        )
        
        for i in range(pipe_width // 2):
            factor = 1 - (i / (pipe_width // 2)) * 0.3
            for c in range(3):
                pipe_image[pipe_y + i, :, c] = np.clip(
                    pipe_image[pipe_y + i, :, c].astype(np.float32) * factor,
                    0, 255
                ).astype(np.uint8)
        
        leak_x = np.random.randint(w // 4, 3 * w // 4)
        leak_width = np.random.randint(30, 80)
        leak_height = np.random.randint(20, 60)
        
        leak_color = np.array([20, 15, 10])
        if np.random.random() > 0.5:
            leak_color = np.array([10, 8, 5])
        
        for y in range(pipe_y, pipe_y + leak_height + pipe_width // 2):
            drip_width = int(leak_width * (1 + (y - pipe_y) / (leak_height + 10)))
            start_x = max(0, leak_x - drip_width // 2)
            end_x = min(w, leak_x + drip_width // 2)
            
            intensity = 1 - (y - pipe_y) / (leak_height + pipe_width // 2) * 0.5
            
            for x in range(start_x, end_x):
                for c in range(3):
                    original = pipe_image[y, x, c]
                    pipe_image[y, x, c] = np.clip(
                        original * intensity + leak_color[c] * (1 - intensity),
                        0, 255
                    ).astype(np.uint8)
        
        bbox_x1 = leak_x - leak_width // 2
        bbox_y1 = pipe_y - 5
        bbox_x2 = leak_x + leak_width // 2 + leak_height // 2
        bbox_y2 = pipe_y + leak_height + pipe_width // 2 + 5
        
        leak_region = LeakRegion(
            x=max(0, bbox_x1),
            y=max(0, bbox_y1),
            width=min(w - max(0, bbox_x1), bbox_x2 - bbox_x1),
            height=min(h - max(0, bbox_y1), bbox_y2 - bbox_y1),
            leak_type="pipe_leak",
            class_id=self.class_mapping["pipe_leak"]
        )
        
        return pipe_image, leak_region
    
    def generate_ground_leak(
        self,
        image: np.ndarray
    ) -> Tuple[np.ndarray, LeakRegion]:
        h, w = image.shape[:2]
        
        center_x = np.random.randint(w // 4, 3 * w // 4)
        center_y = np.random.randint(h // 2, 3 * h // 4)
        
        leak_width = np.random.randint(60, 150)
        leak_height = np.random.randint(40, 100)
        
        mask = np.zeros((h, w), dtype=np.float32)
        
        num_blobs = np.random.randint(3, 8)
        for _ in range(num_blobs):
            x = np.random.randint(
                max(0, center_x - leak_width // 2),
                min(w, center_x + leak_width // 2)
            )
            y = np.random.randint(
                max(0, center_y - leak_height // 2),
                min(h, center_y + leak_height // 2)
            )
            radius = np.random.randint(15, 40)
            
            temp_mask = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(
                temp_mask,
                (x, y),
                (radius, int(radius * np.random.uniform(0.6, 1.0))),
                np.random.randint(0, 180),
                0, 360, 1.0, -1
            )
            mask = np.maximum(mask, temp_mask)
        
        mask = cv2.GaussianBlur(mask, (15, 15), 0)
        
        leak_image = image.copy()
        
        leak_color = np.array([15, 12, 8])
        if np.random.random() > 0.5:
            leak_color = np.array([25, 20, 15])
        
        for y in range(h):
            for x in range(w):
                if mask[y, x] > 0.1:
                    intensity = mask[y, x] * np.random.uniform(0.6, 0.9)
                    for c in range(3):
                        original = image[y, x, c]
                        leak_image[y, x, c] = np.clip(
                            original * (1 - intensity) + leak_color[c] * intensity,
                            0, 255
                        ).astype(np.uint8)
        
        coords = np.where(mask > 0.2)
        if len(coords[0]) > 0:
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()
            
            bbox_x1 = max(0, x_min - 5)
            bbox_y1 = max(0, y_min - 5)
            bbox_x2 = min(w, x_max + 5)
            bbox_y2 = min(h, y_max + 5)
        else:
            bbox_x1 = max(0, center_x - leak_width // 2)
            bbox_y1 = max(0, center_y - leak_height // 2)
            bbox_x2 = min(w, center_x + leak_width // 2)
            bbox_y2 = min(h, center_y + leak_height // 2)
        
        leak_region = LeakRegion(
            x=bbox_x1,
            y=bbox_y1,
            width=bbox_x2 - bbox_x1,
            height=bbox_y2 - bbox_y1,
            leak_type="ground_leak",
            class_id=self.class_mapping["ground_leak"]
        )
        
        return leak_image, leak_region
    
    def generate_single_image(
        self,
        idx: int
    ) -> Tuple[str, Dict]:
        image = self.generate_background()
        
        has_shadow = np.random.random() > 0.3
        if has_shadow:
            image = self.add_shadow(image)
        
        leak_regions = []
        
        leak_scenario = np.random.choice(["no_leak", "pipe_leak", "ground_leak", "both_leaks"])
        
        if leak_scenario == "no_leak":
            pass
        
        elif leak_scenario == "pipe_leak":
            image, region = self.generate_pipe_leak(image)
            leak_regions.append(region)
        
        elif leak_scenario == "ground_leak":
            image, region = self.generate_ground_leak(image)
            leak_regions.append(region)
        
        else:
            image, region1 = self.generate_pipe_leak(image)
            image, region2 = self.generate_ground_leak(image)
            leak_regions.extend([region1, region2])
        
        if np.random.random() > 0.5:
            brightness = np.random.uniform(0.8, 1.2)
            image = np.clip(image.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
        
        if np.random.random() > 0.7:
            image = cv2.GaussianBlur(image, (3, 3), 0)
        
        image_id = f"image_{idx:06d}"
        
        image_path = self.images_dir / f"{image_id}.jpg"
        cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        
        bboxes = []
        class_ids = []
        class_names = []
        
        for region in leak_regions:
            x1 = region.x
            y1 = region.y
            x2 = region.x + region.width
            y2 = region.y + region.height
            
            bboxes.append([float(x1), float(y1), float(x2), float(y2)])
            class_ids.append(region.class_id)
            class_names.append(region.leak_type)
        
        annotation = {
            "image_id": image_id,
            "image_path": str(image_path),
            "bboxes": bboxes,
            "class_ids": class_ids,
            "class_names": class_names,
            "has_shadow": has_shadow,
            "scenario": leak_scenario
        }
        
        ann_path = self.annotations_dir / f"{image_id}.json"
        with open(ann_path, "w", encoding="utf-8") as f:
            json.dump(annotation, f, indent=2)
        
        return image_id, annotation
    
    def generate_dataset(self) -> List[Dict]:
        print(f"Generating {self.num_images} synthetic images...")
        
        annotations = []
        for idx in tqdm(range(self.num_images)):
            image_id, ann = self.generate_single_image(idx)
            annotations.append(ann)
        
        dataset_info = {
            "name": "synthetic_oil_leak_detection",
            "num_images": self.num_images,
            "image_size": self.image_size,
            "classes": self.class_names,
            "class_mapping": self.class_mapping,
            "annotations": annotations
        }
        
        info_path = self.output_dir / "dataset_info.json"
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(dataset_info, f, indent=2)
        
        print(f"Dataset generated at: {self.output_dir}")
        print(f"Images: {len(self.image_files)}")
        print(f"Annotations: {len(annotations)}")
        
        return annotations


def generate_dataset(
    output_dir: str,
    num_images: int = 1000,
    image_size: Tuple[int, int] = (640, 640),
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Dict[str, str]:
    total = 1.0
    if abs(train_ratio + val_ratio + test_ratio - total) > 1e-6:
        raise ValueError("Sum of ratios must be 1.0")
    
    output_path = Path(output_dir)
    train_dir = output_path / "train"
    val_dir = output_path / "val"
    test_dir = output_path / "test"
    
    train_generator = SyntheticOilLeakGenerator(
        str(train_dir),
        image_size=image_size,
        num_images=int(num_images * train_ratio),
        random_seed=random_seed
    )
    train_generator.generate_dataset()
    
    val_generator = SyntheticOilLeakGenerator(
        str(val_dir),
        image_size=image_size,
        num_images=int(num_images * val_ratio),
        random_seed=random_seed + 1000
    )
    val_generator.generate_dataset()
    
    if test_ratio > 0:
        test_generator = SyntheticOilLeakGenerator(
            str(test_dir),
            image_size=image_size,
            num_images=int(num_images * test_ratio),
            random_seed=random_seed + 2000
        )
        test_generator.generate_dataset()
    
    return {
        "train": str(train_dir),
        "val": str(val_dir),
        "test": str(test_dir)
    }
