"""
Module 1: License Plate Detection (YOLOv8 Only)
=================================================
Sử dụng model YOLOv8 đã được fine-tune cho biển số VN.
Đơn giản, nhanh, chỉ trả về biển số thật.
"""
import logging
import functools
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from app.config import DETECTION_CONFIG
from app.error_handler import ALPRError, ErrorCode
from app.utils import image_to_base64

logger = logging.getLogger("alpr.detector")


# ============================================================
# Data Classes
# ============================================================
@dataclass
class DetectedPlate:
    """Kết quả phát hiện 1 biển số."""
    bounding_box: Tuple[int, int, int, int]   # (x, y, w, h)
    cropped_image: np.ndarray                 # Ảnh biển số đã cắt
    contour: np.ndarray                       # Contour biển số
    confidence: float = 0.0                   # Độ tin cậy
    corners: Optional[np.ndarray] = None
    cropped_base64: str = ""


# ============================================================
# Main Detector Class
# ============================================================
class PlateDetector:
    """Phát hiện biển số xe bằng YOLOv8."""

    def __init__(self, config: Optional[dict] = None):
        self.cfg = config or DETECTION_CONFIG
        self.plate_classes = [0, 1]  # 0: long-plate, 1: short-plate

        logger.info("Initializing YOLOv8 License Plate Detector")

        try:
            import torch
            original_load = torch.load
            @functools.wraps(original_load)
            def patched_load(*args, **kwargs):
                if 'weights_only' in kwargs:
                    kwargs['weights_only'] = False
                return original_load(*args, **kwargs)

            torch.load = patched_load
            try:
                self.model = YOLO(self.cfg["model_path"])
            finally:
                torch.load = original_load
        except Exception as e:
            logger.error("Failed to load YOLO model: %s", e)
            raise RuntimeError(f"YOLO model initialization failed: {e}")

    # ----------------------------------------------------------
    # Public API
    # ----------------------------------------------------------
    def detect(self, image: np.ndarray) -> List[DetectedPlate]:
        """Phát hiện biển số xe bằng YOLOv8."""
        if image is None or image.size == 0:
            raise ALPRError(ErrorCode.ERR_01, "Ảnh đầu vào không hợp lệ.")

        results = self.model.predict(
            source=image,
            conf=self.cfg["conf_threshold"],
            iou=self.cfg["iou_threshold"],
            verbose=False
        )

        detected_plates: List[DetectedPlate] = []

        if len(results) > 0:
            boxes = results[0].boxes
            for box in boxes:
                cls = int(box.cls[0])
                if cls not in self.plate_classes:
                    continue

                coords = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = coords
                w, h = x2 - x1, y2 - y1

                cropped = image[y1:y2, x1:x2]
                if cropped.size == 0:
                    continue

                plate = DetectedPlate(
                    bounding_box=(x1, y1, w, h),
                    cropped_image=cropped,
                    contour=np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]]),
                    confidence=float(box.conf[0]),
                )
                detected_plates.append(plate)

        if not detected_plates:
            raise ALPRError(ErrorCode.ERR_01, "Không tìm thấy biển số xe nào.")

        # Sắp xếp theo confidence giảm dần, giới hạn max_plates
        detected_plates.sort(key=lambda p: p.confidence, reverse=True)
        detected_plates = detected_plates[:self.cfg["max_plates"]]

        for plate in detected_plates:
            plate.cropped_base64 = image_to_base64(plate.cropped_image)

        logger.info("YOLO detected %d plate(s).", len(detected_plates))
        return detected_plates

    def detect_single(self, image: np.ndarray) -> DetectedPlate:
        plates = self.detect(image)
        return plates[0]

    # ----------------------------------------------------------
    # Visualization
    # ----------------------------------------------------------
    def draw_detections(self, image: np.ndarray, plates: List[DetectedPlate], color=(0, 255, 0), thickness=2) -> np.ndarray:
        res = image.copy()
        for i, p in enumerate(plates):
            x, y, w, h = p.bounding_box
            cv2.rectangle(res, (x, y), (x+w, y+h), color, thickness)
            label = f"Plate #{i+1} ({p.confidence:.0%})"
            cv2.putText(res, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return res
