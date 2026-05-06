"""Configuration for batch license plate detection."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DETECTION_CONFIG = {
    "model_path": "runs/license_plate_vn/weights/best.pt",
    "conf_threshold": 0.4,
    "iou_threshold": 0.45,
    "max_plates": 3,
}
