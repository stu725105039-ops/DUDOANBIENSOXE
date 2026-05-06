# -*- coding: utf-8 -*-
"""
Cách chạy:
    .venv\Scripts\python batch_process_fast.py
"""

import sys
import os
import csv
import re
import time
import logging
import io
import tempfile
from pathlib import Path

# Force UTF-8 để tránh lỗi trên Windows console
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Thiết lập đường dẫn
ROOT_DIR = Path(__file__).resolve().parent
ALPR_DIR = ROOT_DIR / "alpr-system"

# Thêm alpr-system vào sys.path
sys.path.insert(0, str(ALPR_DIR))
os.chdir(str(ALPR_DIR))

# Tắt log rác
logging.basicConfig(level=logging.ERROR)
for lib in ["ultralytics", "ppocr", "paddleocr", "paddle", "PIL",
            "filelock", "alpr", "urllib3", "requests"]:
    logging.getLogger(lib).setLevel(logging.ERROR)

os.environ["FLAGS_enable_onednn"] = "0"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

# Cấu hình
DATASET_DIR = ROOT_DIR / "sumdoc"
if not DATASET_DIR.exists():
    DATASET_DIR = ROOT_DIR / "sumdoc" / "sumdoc"
OUTPUT_CSV = ROOT_DIR / "ketqua_biensoxe.csv"
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def clean_plate_text(text: str) -> str:
    """Chỉ giữ lại chữ hoa A-Z và số 0-9."""
    if not text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def run_ocr_single(reader, image) -> tuple:
    """
    Chạy PaddleOCR 1 lần duy nhất (không multi-variant).
    Trả về (text_cleaned, confidence).
    """
    import cv2
    import numpy as np

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            tmp_path = tmp.name
            cv2.imwrite(tmp_path, image)

        results = reader.ocr(tmp_path)
    except Exception:
        return "", 0.0
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    if not results:
        return "", 0.0

    texts = []
    confs = []

    try:
        if hasattr(results, '__next__'):
            results = list(results)

        for page in results:
            if isinstance(page, dict):
                rec_texts = page.get('rec_texts', page.get('texts', []))
                rec_scores = page.get('rec_scores', page.get('scores', []))
                for i, t in enumerate(rec_texts):
                    t = str(t).upper().strip()
                    c = float(rec_scores[i]) if i < len(rec_scores) else 0.0
                    if t:
                        texts.append(t)
                        confs.append(c)
            elif isinstance(page, list):
                for item in page:
                    if isinstance(item, dict):
                        t = str(item.get('text', item.get('rec_text', ''))).upper().strip()
                        c = float(item.get('confidence', item.get('rec_score', item.get('score', 0.0))))
                        if t:
                            texts.append(t)
                            confs.append(c)
                    elif isinstance(item, (list, tuple)) and len(item) == 2:
                        box, details = item
                        if isinstance(details, (tuple, list)) and len(details) == 2:
                            t = str(details[0]).upper().strip()
                            c = float(details[1])
                            if t:
                                texts.append(t)
                                confs.append(c)
            elif hasattr(page, 'rec_texts'):
                rec_texts = getattr(page, 'rec_texts', [])
                rec_scores = getattr(page, 'rec_scores', [])
                for i, t in enumerate(rec_texts):
                    t = str(t).upper().strip()
                    c = float(rec_scores[i]) if i < len(rec_scores) else 0.0
                    if t:
                        texts.append(t)
                        confs.append(c)
    except Exception:
        return "", 0.0

    if not texts:
        return "", 0.0

    raw_text = " ".join(texts)
    raw_text = re.sub(r"[^A-Z0-9\-\.\s]", "", raw_text.upper())
    avg_conf = sum(confs) / len(confs) if confs else 0.0
    return raw_text, avg_conf


def load_already_done(csv_path: Path) -> set:
    """Đọc các filename đã xử lý trong CSV (để resume)."""
    done = set()
    if csv_path.exists():
        try:
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                next(reader, None)  # skip header
                for row in reader:
                    if row:
                        done.add(row[0])
        except Exception:
            pass
    return done


def main():
    import cv2
    import numpy as np

    # Kiểm tra dataset 
    if not DATASET_DIR.exists():
        print(f"[ERROR] Khong tim thay thu muc dataset: {DATASET_DIR}")
        sys.exit(1)

    # Lấy danh sách ảnh
    image_files = sorted(
        [f for f in DATASET_DIR.iterdir()
         if f.is_file() and f.suffix.lower() in SUPPORTED_EXT],
        key=lambda x: x.name,
    )
    total = len(image_files)

    # Kiểm tra resume 
    done_set = load_already_done(OUTPUT_CSV)
    resume_mode = len(done_set) > 0

    print()
    print("=" * 65)
    print("  BATCH PROCESSING BIEN SO XE - FAST MODE")
    print("=" * 65)
    print(f"  Tong so anh    : {total}")
    print(f"  Da xu ly       : {len(done_set)}")
    print(f"  Con lai        : {total - len(done_set)}")
    print(f"  Output CSV     : {OUTPUT_CSV}")
    print(f"  Resume mode    : {'YES' if resume_mode else 'NO'}")
    print("=" * 65)
    print()

    # Khởi tạo YOLO detector 
    print("[*] Khoi tao YOLO detector...")
    try:
        from app.modules.detector import PlateDetector
        detector = PlateDetector()
        print("[OK] YOLO detector san sang.")
    except Exception as e:
        print(f"[ERROR] Khong khoi tao duoc detector: {e}")
        sys.exit(1)

    # Khởi tạo PaddleOCR 
    print("[*] Khoi tao PaddleOCR (lan dau mat 30-60 giay)...")
    try:
        from paddleocr import PaddleOCR
        ocr_reader = PaddleOCR(
            lang="en",
            device="cpu",
            use_angle_cls=True,
            enable_mkldnn=False,
        )
        # Warm-up: chạy 1 ảnh trắng để load model
        dummy = np.ones((64, 256, 3), dtype=np.uint8) * 255
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            tmp_path = tmp.name
            cv2.imwrite(tmp_path, dummy)
        try:
            ocr_reader.ocr(tmp_path)
        except Exception:
            pass
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        print("[OK] PaddleOCR san sang.\n")
    except Exception as e:
        print(f"[ERROR] Khong khoi tao duoc PaddleOCR: {e}")
        sys.exit(1)

    # Mở file CSV (append nếu resume, write nếu mới)
    file_mode = "a" if resume_mode else "w"
    with open(OUTPUT_CSV, file_mode, newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.writer(csvfile)
        if not resume_mode:
            writer.writerow(["Filename", "Biensoxe"])

        processed = len(done_set)
        failed = 0
        no_plate = 0
        start_time = time.time()
        idx_global = 0

        for img_path in image_files:
            filename = img_path.name
            idx_global += 1

            # Skip nếu đã xử lý
            if filename in done_set:
                continue

            # Đọc ảnh
            img = None
            try:
                img_bytes = np.fromfile(str(img_path), dtype=np.uint8)
                img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
            except Exception:
                pass

            if img is None:
                writer.writerow([filename, ""])
                csvfile.flush()
                failed += 1
                print(f"  [{idx_global:>4}/{total}] [FAIL] {filename} - Khong doc duoc anh")
                continue

            # Bước 1: YOLO detection
            plate_texts = []
            try:
                detected_plates = detector.detect(img)

                for plate in detected_plates:
                    cropped = plate.cropped_image
                    if cropped is None or cropped.size == 0:
                        continue

                    # Upscale nếu nhỏ
                    h, w = cropped.shape[:2]
                    if h < 64:
                        scale = 64 / h
                        cropped = cv2.resize(cropped,
                                             (int(w * scale), int(h * scale)),
                                             interpolation=cv2.INTER_CUBIC)

                    # Bước 2: OCR (1 lần duy nhất)
                    text_raw, conf = run_ocr_single(ocr_reader, cropped)
                    text_clean = clean_plate_text(text_raw)
                    if text_clean:
                        plate_texts.append(text_clean)

            except Exception as e:
                pass  # Ảnh không có biển hoặc lỗi khác

            biensoxe = "||".join(plate_texts) if plate_texts else ""
            writer.writerow([filename, biensoxe])
            csvfile.flush()

            if plate_texts:
                processed += 1
            else:
                no_plate += 1

            # In tiến trình mỗi 50 ảnh
            remaining_done = processed + no_plate + failed - len(done_set)
            if remaining_done % 50 == 0 or idx_global == total:
                elapsed = time.time() - start_time
                speed = remaining_done / elapsed if elapsed > 0 else 0
                eta_s = (total - idx_global) / speed if speed > 0 else 0
                print(
                    f"  [{idx_global:>4}/{total}] "
                    f"Co BSX: {processed}  Khong BSX: {no_plate}  Loi: {failed}  "
                    f"| {speed:.1f} anh/s | ETA: {eta_s/60:.0f}p {eta_s%60:.0f}s"
                )

    # Tổng kết
    total_time = time.time() - start_time
    print()
    print("=" * 65)
    print("  HOAN THANH!")
    print("=" * 65)
    print(f"  Tong anh       : {total}")
    print(f"  Co bien so     : {processed}")
    print(f"  Khong BSX      : {no_plate}")
    print(f"  Loi doc anh    : {failed}")
    print(f"  Thoi gian      : {total_time/60:.1f} phut")
    print(f"  Toc do TB      : {(total - len(done_set) + failed + no_plate) / max(total_time, 1):.1f} anh/s")
    print(f"  File CSV       : {OUTPUT_CSV}")
    print("=" * 65)


if __name__ == "__main__":
    main()
