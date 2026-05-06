# -*- coding: utf-8 -*-
"""Fill blank rows in ketqua_biensoxe.csv with direct PaddleOCR fallback."""

import csv
import io
import os
import re
import sys
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "buffer"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

ROOT_DIR = Path(__file__).resolve().parent
CSV_PATH = ROOT_DIR / "ketqua_biensoxe.csv"
DATASET_DIR = ROOT_DIR / "sumdoc"

os.environ["FLAGS_enable_onednn"] = "0"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"


def clean_text(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def extract_texts(results):
    texts = []
    if not results:
        return texts
    if hasattr(results, "__next__"):
        results = list(results)
    for page in results:
        if isinstance(page, dict):
            for text in page.get("rec_texts", page.get("texts", [])):
                cleaned = clean_text(str(text))
                if cleaned:
                    texts.append(cleaned)
        elif isinstance(page, list):
            for item in page:
                if isinstance(item, dict):
                    cleaned = clean_text(str(item.get("text", item.get("rec_text", ""))))
                    if cleaned:
                        texts.append(cleaned)
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    details = item[1]
                    if isinstance(details, (tuple, list)) and details:
                        cleaned = clean_text(str(details[0]))
                        if cleaned:
                            texts.append(cleaned)
        elif hasattr(page, "rec_texts"):
            for text in getattr(page, "rec_texts", []):
                cleaned = clean_text(str(text))
                if cleaned:
                    texts.append(cleaned)
    return texts


def ocr_image(reader, image_path: Path) -> str:
    import cv2
    import numpy as np

    image_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if image is None:
        return ""

    max_side = max(image.shape[:2])
    if max_side > 1600:
        scale = 1600 / max_side
        image = cv2.resize(
            image,
            (int(image.shape[1] * scale), int(image.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
            cv2.imwrite(tmp_path, image)
        texts = extract_texts(reader.ocr(tmp_path))
        return "".join(texts)
    except Exception:
        return ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def main():
    from paddleocr import PaddleOCR

    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    blanks = [row for row in rows if not row["Biensoxe"]]
    print(f"Blank rows before fallback: {len(blanks)}", flush=True)
    if not blanks:
        return

    reader = PaddleOCR(
        lang="en",
        device="cpu",
        use_angle_cls=True,
        enable_mkldnn=False,
    )

    filled = 0
    for idx, row in enumerate(blanks, 1):
        image_path = DATASET_DIR / row["Filename"]
        text = ocr_image(reader, image_path)
        if text:
            row["Biensoxe"] = text
            filled += 1
        if idx % 25 == 0 or idx == len(blanks):
            print(f"Processed blanks: {idx}/{len(blanks)} | filled: {filled}", flush=True)

        with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["Filename", "Biensoxe"])
            writer.writeheader()
            writer.writerows(rows)

    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Filename", "Biensoxe"])
        writer.writeheader()
        writer.writerows(rows)

    remaining = sum(1 for row in rows if not row["Biensoxe"])
    print(f"Blank rows after fallback: {remaining}", flush=True)


if __name__ == "__main__":
    main()
