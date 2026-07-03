"""
Evaluate FD-YOLO-Skin checkpoint on the held-out test split.
Usage:
    python evaluate.py
    python evaluate.py --weights checkpoints/best.pt
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Evaluate FD-YOLO-Skin on test set")
    parser.add_argument(
        "--weights",
        type=str,
        default="checkpoints/best.pt",
        help="Path to model weights (.pt)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="yolo_dataset.yaml",
        help="Ultralytics dataset YAML",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    weights = (repo_root / args.weights).resolve()
    data_yaml = (repo_root / args.data).resolve()

    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        conf=args.conf,
        iou=args.iou,
        plots=True,
        save_json=True,
        project=str(repo_root / "results" / "eval"),
        name="test_eval",
        exist_ok=True,
    )

    summary = {
        "model_path": str(weights),
        "data_yaml": str(data_yaml),
        "evaluation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "metrics": {
            "mAP50": float(metrics.box.map50),
            "mAP50-95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
        },
    }

    out_dir = repo_root / "results" / "eval" / "test_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "test_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Test Set Results ===")
    for k, v in summary["metrics"].items():
        print(f"  {k}: {v:.4f}")
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
