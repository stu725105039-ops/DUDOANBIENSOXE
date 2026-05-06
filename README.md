# License Plate OCR Batch

Project doc bien so xe tu dataset `sumdoc/` gom 4600 anh va xuat ket qua ra file CSV.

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

## Cau truc file 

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
- `.venv/` khong nen day len Git.
# DADUDOANBIENSOXE
