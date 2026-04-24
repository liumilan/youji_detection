import os
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

from utils.metrics import Detection, GroundTruth


@dataclass
class Annotation:
    image_id: str
    bboxes: List[Tuple[float, float, float, float]]
    class_ids: List[int]
    class_names: List[str]


class OilLeakDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        transform=None,
        image_size: Tuple[int, int] = (640, 640),
        return_ground_truth: bool = True
    ):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.image_size = image_size
        self.return_ground_truth = return_ground_truth
        
        self.images_dir = self.data_dir / "images"
        self.annotations_dir = self.data_dir / "annotations"
        
        self.image_files = sorted(list(self.images_dir.glob("*.jpg")) + 
                                   list(self.images_dir.glob("*.png")))
        self._load_annotations()
    
    def _load_annotations(self):
        self.annotations = {}
        
        for img_path in self.image_files:
            img_id = img_path.stem
            ann_path = self.annotations_dir / f"{img_id}.json"
            
            if ann_path.exists():
                with open(ann_path, "r", encoding="utf-8") as f:
                    ann_data = json.load(f)
                
                self.annotations[img_id] = Annotation(
                    image_id=img_id,
                    bboxes=ann_data.get("bboxes", []),
                    class_ids=ann_data.get("class_ids", []),
                    class_names=ann_data.get("class_names", [])
                )
            else:
                self.annotations[img_id] = Annotation(
                    image_id=img_id,
                    bboxes=[],
                    class_ids=[],
                    class_names=[]
                )
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path = self.image_files[idx]
        img_id = img_path.stem
        
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        annotation = self.annotations.get(img_id, Annotation(
            image_id=img_id, bboxes=[], class_ids=[], class_names=[]
        ))
        
        if self.transform:
            augmented = self.transform(
                image=image,
                bboxes=annotation.bboxes,
                class_ids=annotation.class_ids
            )
            image = augmented["image"]
            bboxes = augmented["bboxes"]
            class_ids = augmented["class_ids"]
        else:
            image = cv2.resize(image, self.image_size)
            bboxes = annotation.bboxes
            class_ids = annotation.class_ids
        
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        
        result = {
            "image": torch.from_numpy(image),
            "image_id": img_id,
            "image_path": str(img_path),
        }
        
        if self.return_ground_truth and bboxes:
            boxes = torch.tensor(bboxes, dtype=torch.float32)
            labels = torch.tensor(class_ids, dtype=torch.int64)
            result["boxes"] = boxes
            result["labels"] = labels
        
        return result
    
    def get_ground_truths(self, idx: int) -> List[GroundTruth]:
        img_id = self.image_files[idx].stem
        annotation = self.annotations.get(img_id)
        
        if annotation is None:
            return []
        
        ground_truths = []
        for bbox, class_id, class_name in zip(annotation.bboxes, annotation.class_ids, annotation.class_names):
            x1, y1, x2, y2 = bbox
            ground_truths.append(GroundTruth(
                x1=x1, y1=y1, x2=x2, y2=y2,
                class_id=class_id, class_name=class_name
            ))
        
        return ground_truths


class DataModule:
    def __init__(
        self,
        train_dir: str,
        val_dir: str,
        test_dir: Optional[str] = None,
        batch_size: int = 8,
        num_workers: int = 4,
        image_size: Tuple[int, int] = (640, 640),
        train_transform=None,
        val_transform=None
    ):
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.test_dir = test_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.train_transform = train_transform
        self.val_transform = val_transform
        
        self._setup_datasets()
    
    def _setup_datasets(self):
        from data.transforms import get_train_transforms, get_val_transforms
        
        if self.train_transform is None:
            self.train_transform = get_train_transforms(self.image_size)
        
        if self.val_transform is None:
            self.val_transform = get_val_transforms(self.image_size)
        
        self.train_dataset = OilLeakDataset(
            data_dir=self.train_dir,
            transform=self.train_transform,
            image_size=self.image_size
        )
        
        self.val_dataset = OilLeakDataset(
            data_dir=self.val_dir,
            transform=self.val_transform,
            image_size=self.image_size
        )
        
        if self.test_dir:
            self.test_dataset = OilLeakDataset(
                data_dir=self.test_dir,
                transform=self.val_transform,
                image_size=self.image_size
            )
        else:
            self.test_dataset = None
    
    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn,
            pin_memory=True
        )
    
    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn,
            pin_memory=True
        )
    
    def test_dataloader(self) -> Optional[DataLoader]:
        if self.test_dataset is None:
            return None
        
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn,
            pin_memory=True
        )
    
    @staticmethod
    def _collate_fn(batch: List[Dict]) -> Dict[str, Any]:
        images = torch.stack([item["image"] for item in batch])
        image_ids = [item["image_id"] for item in batch]
        image_paths = [item["image_path"] for item in batch]
        
        targets = []
        for item in batch:
            target = {}
            if "boxes" in item:
                target["boxes"] = item["boxes"]
                target["labels"] = item["labels"]
            targets.append(target)
        
        return {
            "images": images,
            "image_ids": image_ids,
            "image_paths": image_paths,
            "targets": targets
        }
