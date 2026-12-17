"""Evaluate models/pneumonia.tflite on the 624 test images:  python scripts/evaluate.py"""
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
    print(json.dumps(evaluate(), indent=2))
