"""Small image helpers used by the YOLO detector."""

import base64

import cv2
import numpy as np


def image_to_base64(image: np.ndarray, image_format: str = ".png") -> str:
    success, buffer = cv2.imencode(image_format, image)
    if not success:
        return ""
    return base64.b64encode(buffer).decode("utf-8")
