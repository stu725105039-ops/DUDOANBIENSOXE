"""Minimal error types used by the batch detector."""

from enum import Enum
from typing import Optional


class ErrorCode(str, Enum):
    ERR_01 = "ERR_01"

    @property
    def description(self) -> str:
        descriptions = {
            "ERR_01": "Khong tim thay bien so trong anh.",
        }
        return descriptions.get(self.value, "Loi khong xac dinh.")


class ALPRError(Exception):
    def __init__(
        self,
        error_code: ErrorCode,
        detail: Optional[str] = None,
        source_image_path: Optional[str] = None,
    ):
        self.error_code = error_code
        self.detail = detail or error_code.description
        self.source_image_path = source_image_path
        super().__init__(f"[{error_code.value}] {self.detail}")
