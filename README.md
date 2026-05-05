# License Plate OCR Batch

Project doc bien so xe tu dataset `sumdoc/` gom 4600 anh va xuat ket qua ra file CSV.

Pipeline hien tai gom 2 buoc chinh:

1. YOLO/Ultralytics phat hien va cat vung bien so bang model `best.pt`.
2. PaddleOCR doc ky tu tren vung bien so da cat.

## Ket qua

File ket qua chinh:

```text
ketqua_biensoxe.csv
```

CSV co 2 cot:

```text
Filename,Biensoxe
```

Neu mot anh co nhieu bien so, cac bien so duoc ngan cach bang `||`.

## Cau truc file can giu

```text
batch_process_fast.py
fill_blank_plates.py
ketqua_biensoxe.csv
sumdoc/
alpr-system/
  requirements.txt
  app/
    config.py
    error_handler.py
    utils.py
    __init__.py
    modules/
      detector.py
      __init__.py
  runs/
    license_plate_vn/
      weights/
        best.pt
```

## Cai dat

Neu da co san `.venv/` thi co the chay truc tiep bang Python trong `.venv`.

`.venv/` chi la moi truong Python tren may local, khong nen day len Git. May nao clone repo ve thi tao lai `.venv` va cai thu vien tu `requirements.txt`.

Neu can cai lai moi truong:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r alpr-system\requirements.txt
```

## Chay lai OCR

Chay batch chinh:

```powershell
.venv\Scripts\python batch_process_fast.py
```

Chay fallback de dien them cac dong trong:

```powershell
.venv\Scripts\python fill_blank_plates.py
```

## Ghi chu

- `sumdoc/` la dataset anh dau vao.
- `alpr-system/runs/license_plate_vn/weights/best.pt` la model YOLO dung de phat hien bien so.
- Thu vien `ultralytics` bat buoc phai co de load YOLO model.
- `.venv/` khong nen day len Git.

Neu gap loi:

```text
No module named 'ultralytics'
```

Thi moi truong Python dang chay chua cai YOLO/Ultralytics. Cai lai dependencies bang:

```powershell
.venv\Scripts\pip install -r alpr-system\requirements.txt
```

Hoac cai rieng:

```powershell
.venv\Scripts\pip install ultralytics
```

Khi chay script, nen dung Python trong `.venv`:

```powershell
.venv\Scripts\python batch_process_fast.py
```
"# DNDON-BI-NS-XE"  
"# D-N-D-O-N-BI-N-S-XE" 
"# D-N-D-O-N-BI-N-S-XE" 
"# D-N-D-O-N-BI-N-S-XE" 
"# DNDON-BI-NS-XE"  
"# DUDOANBIENSOXE"  
