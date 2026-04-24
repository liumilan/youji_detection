import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
from dataclasses import dataclass


@dataclass
class ShadowDetectionResult:
    shadow_mask: np.ndarray
    shadow_percentage: float
    shadow_regions: List[Dict[str, Any]]


class ShadowDetector:
    def __init__(
        self,
        method: str = "adaptive",
        threshold: float = 0.3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.method = method
        self.threshold = threshold
        self.device = device
        
        self._setup_methods()
    
    def _setup_methods(self):
        self.methods = {
            "adaptive": self._detect_adaptive,
            "color_based": self._detect_color_based,
            "hsv_based": self._detect_hsv_based,
            "combined": self._detect_combined,
        }
    
    def detect(self, image: np.ndarray) -> ShadowDetectionResult:
        if len(image.shape) == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        detect_func = self.methods.get(self.method, self._detect_adaptive)
        shadow_mask = detect_func(image, gray)
        
        shadow_percentage = np.sum(shadow_mask > 0) / (shadow_mask.shape[0] * shadow_mask.shape[1])
        
        shadow_regions = self._find_shadow_regions(shadow_mask)
        
        return ShadowDetectionResult(
            shadow_mask=shadow_mask,
            shadow_percentage=shadow_percentage,
            shadow_regions=shadow_regions
        )
    
    def _detect_adaptive(
        self,
        image: np.ndarray,
        gray: np.ndarray
    ) -> np.ndarray:
        h, w = gray.shape
        
        blurred = cv2.GaussianBlur(gray, (15, 15), 0)
        
        shadow_mask = np.zeros_like(gray, dtype=np.uint8)
        
        window_size = min(h, w) // 4
        window_size = window_size if window_size % 2 == 1 else window_size + 1
        
        for y in range(0, h, window_size // 2):
            for x in range(0, w, window_size // 2):
                y_end = min(y + window_size, h)
                x_end = min(x + window_size, w)
                
                window = gray[y:y_end, x:x_end]
                
                if window.size == 0:
                    continue
                
                mean_val = np.mean(window)
                std_val = np.std(window)
                
                local_threshold = mean_val - std_val * self.threshold
                
                window_mask = (window < local_threshold).astype(np.uint8) * 255
                
                shadow_mask[y:y_end, x:x_end] = np.maximum(
                    shadow_mask[y:y_end, x:x_end],
                    window_mask
                )
        
        kernel = np.ones((5, 5), np.uint8)
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, kernel)
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_OPEN, kernel)
        
        return shadow_mask
    
    def _detect_color_based(
        self,
        image: np.ndarray,
        gray: np.ndarray
    ) -> np.ndarray:
        if len(image.shape) == 3:
            r = image[:, :, 0].astype(np.float32)
            g = image[:, :, 1].astype(np.float32)
            b = image[:, :, 2].astype(np.float32)
            
            max_val = np.maximum(np.maximum(r, g), b) + 1e-8
            
            r_norm = r / max_val
            g_norm = g / max_val
            b_norm = b / max_val
            
            shadow_indicator = (
                (b_norm > r_norm) & 
                (b_norm > g_norm) & 
                (gray < np.mean(gray) * (1 - self.threshold))
            )
            
            shadow_mask = shadow_indicator.astype(np.uint8) * 255
        else:
            shadow_mask = self._detect_adaptive(image, gray)
        
        return shadow_mask
    
    def _detect_hsv_based(
        self,
        image: np.ndarray,
        gray: np.ndarray
    ) -> np.ndarray:
        if len(image.shape) == 3:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            
            h = hsv[:, :, 0].astype(np.float32)
            s = hsv[:, :, 1].astype(np.float32)
            v = hsv[:, :, 2].astype(np.float32)
            
            mean_v = np.mean(v)
            
            shadow_indicator = (
                (v < mean_v * (1 - self.threshold)) & 
                (s > np.mean(s) * 0.5)
            )
            
            shadow_mask = shadow_indicator.astype(np.uint8) * 255
        else:
            shadow_mask = self._detect_adaptive(image, gray)
        
        return shadow_mask
    
    def _detect_combined(
        self,
        image: np.ndarray,
        gray: np.ndarray
    ) -> np.ndarray:
        mask1 = self._detect_adaptive(image, gray)
        mask2 = self._detect_hsv_based(image, gray)
        
        combined_mask = cv2.bitwise_or(mask1, mask2)
        
        kernel = np.ones((7, 7), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        
        return combined_mask
    
    def _find_shadow_regions(
        self,
        shadow_mask: np.ndarray
    ) -> List[Dict[str, Any]]:
        regions = []
        
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            shadow_mask, connectivity=8
        )
        
        for i in range(1, num_labels):
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            
            if area < 100:
                continue
            
            regions.append({
                "bbox": [int(x), int(y), int(x + w), int(y + h)],
                "area": int(area),
                "centroid": [float(centroids[i, 0]), float(centroids[i, 1])]
            })
        
        return regions
    
    def apply_shadow_mask(
        self,
        image: np.ndarray,
        shadow_mask: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        result = image.copy()
        
        mask_3ch = np.stack([shadow_mask > 0] * 3, axis=2)
        
        shadow_color = np.array([50, 50, 80], dtype=np.uint8)
        
        result[mask_3ch] = cv2.addWeighted(
            result[mask_3ch].reshape(-1, 3),
            1 - alpha,
            np.full_like(result[mask_3ch].reshape(-1, 3), shadow_color),
            alpha,
            0
        ).reshape(-1)
        
        return result


class SimpleShadowRemover:
    def __init__(
        self,
        method: str = "histogram_matching",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.method = method
        self.device = device
        
        self.methods = {
            "histogram_matching": self._remove_histogram_matching,
            "illumination_correction": self._remove_illumination_correction,
            "multi_scale": self._remove_multi_scale,
        }
    
    def remove_shadow(
        self,
        image: np.ndarray,
        shadow_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        if shadow_mask is None:
            detector = ShadowDetector(method="combined")
            result = detector.detect(image)
            shadow_mask = result.shadow_mask
        
        remove_func = self.methods.get(self.method, self._remove_histogram_matching)
        return remove_func(image, shadow_mask)
    
    def _remove_histogram_matching(
        self,
        image: np.ndarray,
        shadow_mask: np.ndarray
    ) -> np.ndarray:
        result = image.copy()
        
        shadow_binary = shadow_mask > 0
        non_shadow_binary = ~shadow_binary
        
        if np.sum(shadow_binary) == 0 or np.sum(non_shadow_binary) == 0:
            return result
        
        for c in range(3):
            shadow_pixels = image[:, :, c][shadow_binary]
            non_shadow_pixels = image[:, :, c][non_shadow_binary]
            
            if len(shadow_pixels) == 0 or len(non_shadow_pixels) == 0:
                continue
            
            shadow_hist, _ = np.histogram(shadow_pixels, bins=256, range=(0, 256))
            non_shadow_hist, _ = np.histogram(non_shadow_pixels, bins=256, range=(0, 256))
            
            shadow_cdf = shadow_hist.cumsum() / shadow_hist.sum()
            non_shadow_cdf = non_shadow_hist.cumsum() / non_shadow_hist.sum()
            
            lookup_table = np.zeros(256, dtype=np.uint8)
            for i in range(256):
                shadow_cdf_val = shadow_cdf[i]
                closest_idx = np.argmin(np.abs(non_shadow_cdf - shadow_cdf_val))
                lookup_table[i] = closest_idx
            
            channel = image[:, :, c].copy()
            channel[shadow_binary] = lookup_table[channel[shadow_binary]]
            result[:, :, c] = channel
        
        return result
    
    def _remove_illumination_correction(
        self,
        image: np.ndarray,
        shadow_mask: np.ndarray
    ) -> np.ndarray:
        result = image.copy().astype(np.float32)
        
        shadow_binary = shadow_mask > 0
        non_shadow_binary = ~shadow_binary
        
        if np.sum(shadow_binary) == 0 or np.sum(non_shadow_binary) == 0:
            return result.astype(np.uint8)
        
        for c in range(3):
            shadow_mean = np.mean(image[:, :, c][shadow_binary])
            non_shadow_mean = np.mean(image[:, :, c][non_shadow_binary])
            
            shadow_std = np.std(image[:, :, c][shadow_binary])
            non_shadow_std = np.std(image[:, :, c][non_shadow_binary])
            
            if shadow_std < 1e-6:
                shadow_std = 1.0
            
            channel = image[:, :, c].astype(np.float32)
            normalized = (channel - shadow_mean) * (non_shadow_std / shadow_std) + non_shadow_mean
            
            result[:, :, c] = np.clip(normalized, 0, 255)
        
        return result.astype(np.uint8)
    
    def _remove_multi_scale(
        self,
        image: np.ndarray,
        shadow_mask: np.ndarray
    ) -> np.ndarray:
        pyramid = []
        scales = [1.0, 0.5, 0.25]
        
        for scale in scales:
            h, w = image.shape[:2]
            new_h, new_w = int(h * scale), int(w * scale)
            
            scaled_image = cv2.resize(image, (new_w, new_h))
            scaled_mask = cv2.resize(shadow_mask, (new_w, new_h))
            
            corrected = self._remove_illumination_correction(scaled_image, scaled_mask)
            pyramid.append(corrected)
        
        result = np.zeros_like(image, dtype=np.float32)
        weights = np.zeros((image.shape[0], image.shape[1], 1), dtype=np.float32)
        
        for i, (scale, corrected) in enumerate(zip(scales, pyramid)):
            upsampled = cv2.resize(corrected, (image.shape[1], image.shape[0]))
            weight = 1.0 / (i + 1)
            
            result += upsampled.astype(np.float32) * weight
            weights += weight
        
        result = result / weights
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
