# Dataset Documentation

## Source

- **Name:** ISIC-style skin lesion detection dataset (single class: `micronucleus`)
- **Image naming:** `ISIC_*.jpg`
- **Annotation:** YOLO bounding-box format (converted from PNG segmentation masks)

## Split (seed = 42, ratio 70 / 20 / 10)

| Split | Images | Labels |
|-------|--------|--------|
| Train | 7,010  | 7,010  |
| Val   | 2,003  | 2,003  |
| Test  | 1,002  | 1,002  |
| **Total** | **10,015** | **10,015** |

Full file list: `dataset/split_info.txt`

## Directory layout

```
dataset/
├── train/
│   ├── images/   # *.jpg
│   └── labels/   # *.txt (YOLO: class cx cy w h, normalized)
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

## Preprocessing

- Training input size: **640 × 640** (Ultralytics letterbox resize)
- Class count: **1** (`micronucleus`)

## Regenerating from raw masks (optional)

If you obtain the raw folders `data_skin/` (images) and `label_skin/` (PNG masks):

```bash
python convert_mask_to_yolo.py
python split_dataset.py
```

These raw folders were **not** copied into this release to avoid duplication (~5 GB). The ready-to-use `train/val/test` splits are included.
