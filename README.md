# FD-YOLO-Skin — Paper Code & Data Release

**Repository:** [https://github.com/daguaishou0110/skin2](https://github.com/daguaishou0110/skin2)

Frequency-Domain Enhanced YOLO for single-class skin (micronucleus) lesion detection.

This folder contains **paper-related code and data only**, extracted from `skin2/` and excluding undergraduate thesis materials (`本科毕设材料/`), duplicate folders, Web UI bundles, and raw dataset archives.

---

## Directory structure

```
FD-YOLO-Skin-Code/
├── models/
│   └── frequency_modules.py    # FMSFF + FDCL modules
├── dataset/
│   ├── train/ val/ test/       # 7010 / 2003 / 1002 images + YOLO labels
│   └── split_info.txt          # split manifest (seed=42)
├── checkpoints/
│   ├── yolov8n.pt              # pretrained backbone
│   ├── best.pt                 # best FD-YOLO-Skin weights (run 4)
│   └── last.pt
├── results/
│   └── skin_disease_detection4/  # paper figures & test metrics
├── docs/
│   ├── INNOVATION.md           # module design notes
│   └── DATASET.md              # dataset statistics
├── train_with_innovation.py    # main training script
├── evaluate.py                 # test-set evaluation
├── split_dataset.py            # regenerate train/val/test split
├── convert_mask_to_yolo.py     # mask → YOLO label converter
├── config.yaml                 # FMSFF/FDCL/training hyperparameters
├── yolo_dataset.yaml           # Ultralytics dataset config
└── requirements.txt
```

**Total size:** ~2.6 GB (mostly `dataset/`)

---

## Environment

```bash
pip install -r requirements.txt
```

Requires Python 3.8+, PyTorch, and `ultralytics`.

---

## Quick start

### 1. Evaluate bundled checkpoint (reproduce paper test numbers)

```bash
python evaluate.py --weights checkpoints/best.pt
```

Expected test metrics (from `results/skin_disease_detection4/test_results.json`):

| Metric | Value |
|--------|-------|
| mAP@0.5 | 0.9903 |
| mAP@0.5:0.95 | 0.9049 |
| Precision | 0.9794 |
| Recall | 0.9851 |

### 2. Train FD-YOLO-Skin from scratch

```bash
python train_with_innovation.py
```

Uses `config.yaml` + `yolo_dataset.yaml`. Outputs go to `runs/detect/` (created at train time).

---

## Key modules

| Module | File | Role |
|--------|------|------|
| **FMSFF** | `models/frequency_modules.py` | FFT-based multi-scale fusion in YOLO neck |
| **FDCL** | `models/frequency_modules.py` | Frequency-domain contrastive learning (training only) |
| **Training** | `train_with_innovation.py` | Integrates modules into YOLOv8 + contrastive loss |

See `docs/INNOVATION.md` for design details.

---

## What was excluded (from original `skin2/`)

| Excluded | Reason |
|----------|--------|
| `本科毕设材料/` | Undergraduate thesis / proposal documents |
| `code/` | Duplicate copy of scripts + nested git repo |
| `dataset.rar` (~8.8 GB) | Archive duplicate of extracted data |
| `dataset/data_skin/`, `label_skin/` | Raw images/masks; splits already included |
| `fdcl_yolo/`, `fdcl_yolo.zip` | Redundant portable subset |
| `app.py`, `templates/`, `dist/` | Web demo (not required for paper reproduction) |
| `.idea/`, `__pycache__/` | IDE/cache |
| `skin2.pptx`, thesis `.docx` | Presentation / thesis formatting |
| Intermediate runs (`skin_disease_detection{1,2,3}`) | Superseded by run 4 |

---

## Citation

If you use this code, please cite the FD-YOLO-Skin paper (Frontiers submission).

---

## Notes for manuscript revision

The **actual experiments** in this repo use the **ISIC-style local dataset** (10,015 images, see `docs/DATASET.md`), not the Roboflow URL mentioned in the cover letter. Update the revision manuscript Table 2 and Data Availability statement to match these real statistics before submission.
