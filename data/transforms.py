import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Tuple, Callable


def get_train_transforms(
    image_size: Tuple[int, int] = (640, 640),
    augment: bool = True
) -> Callable:
    transform_list = [
        A.Resize(height=image_size[0], width=image_size[1]),
    ]
    
    if augment:
        transform_list.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=15,
                p=0.5
            ),
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
                p=0.5
            ),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.RandomBrightnessContrast(p=0.4),
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.3),
        ])
    
    transform_list.extend([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2(),
    ])
    
    bbox_params = A.BboxParams(
        format="pascal_voc",
        label_fields=["class_ids"],
        min_visibility=0.3
    )
    
    return A.Compose(
        transform_list,
        bbox_params=bbox_params
    )


def get_val_transforms(
    image_size: Tuple[int, int] = (640, 640)
) -> Callable:
    transform_list = [
        A.Resize(height=image_size[0], width=image_size[1]),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2(),
    ]
    
    bbox_params = A.BboxParams(
        format="pascal_voc",
        label_fields=["class_ids"],
        min_visibility=0.0
    )
    
    return A.Compose(
        transform_list,
        bbox_params=bbox_params
    )


def get_inference_transforms(
    image_size: Tuple[int, int] = (640, 640)
) -> Callable:
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2(),
    ])


def get_shadow_removal_transforms(
    image_size: Tuple[int, int] = (256, 256)
) -> Callable:
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
            max_pixel_value=255.0
        ),
        ToTensorV2(),
    ])
