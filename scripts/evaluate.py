"""Evaluate models/pneumonia.tflite on the 624 test images:  python scripts/evaluate.py"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "app"))

from classifier import PneumoniaClassifier


def evaluate():
    classifier = PneumoniaClassifier()
    scores = {c: np.array([classifier.predict(Image.open(f)) for f in sorted((ROOT / "Data_224/test" / c).iterdir())])
              for c in ("NORMAL", "PNEUMONIA")}
    normal, pneumonia = scores["NORMAL"], scores["PNEUMONIA"]
    right = int((normal < 0.5).sum() + (pneumonia >= 0.5).sum())
    return {
        "accuracy": right / (len(normal) + len(pneumonia)),
        "pneumonia_found": f"{(pneumonia >= 0.5).sum()} of {len(pneumonia)}",
        "normal_recognised": f"{(normal < 0.5).sum()} of {len(normal)}",
        "roc_auc": float(np.mean((pneumonia[:, None] > normal) + 0.5 * (pneumonia[:, None] == normal))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-auc", type=float, default=0.0)
    parser.add_argument("--min-recall", type=float, default=0.0, help="share of pneumonias that must be found")
    args = parser.parse_args()
    result = evaluate()
    print(json.dumps(result, indent=2))
    found, total = map(int, result["pneumonia_found"].split(" of "))
    if result["roc_auc"] < args.min_auc or found / total < args.min_recall:
        sys.exit("The model is worse than required.")
